using UnityEngine;
using UnityEngine.XR;
using Unity.XR.CoreUtils;
using Unity.XR.PXR;
using KrispXR.Volumetric4D;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

/// <summary>Floor-relative, world-fixed MR preview. No camera-parented volume.</summary>
public sealed class HeadsetPlayback : MonoBehaviour
{
    public VolumetricPlayer Player;
    // Optional Lab-only second piece. The single-capture Preview path is unchanged.
    public VolumetricPlayer OppositePlayer;
    public VolumetricPlayer ArtPlayer;
    public string OppositeCaptureId, OppositeCaptureName;
    public bool SideBySideComparison;
    public float ComparisonSpacing = 1.5f;
    public int MinimumActiveBudget=32768, OppositeMinimumActiveBudget=32768;
    public IEnumerable<VolumetricPlayer> Players { get { if(Player!=null)yield return Player; if(OppositePlayer!=null)yield return OppositePlayer; if(ArtPlayer!=null)yield return ArtPlayer; } }
    public bool HasLoadedCapture=>(Player!=null&&Player.PointCount>0)||(OppositePlayer!=null&&OppositePlayer.PointCount>0);
    public XROrigin Rig;
    public string CaptureName;
    public string CaptureId;
    public float PlacementDistance = 2f;
    public int QualityRevision;
    public string GeometryProvider = "smplx";
    public string RendererBuildId = "unidentified";
    public float FloorOffset;
    public float SubjectScale = 1;
    bool previousPlay, previousPlace, placed, trackingUsable, poseValid, resumePlayback = true;
    float sampleStart;
    int sampleFrames;
    Renderer[] volumeRenderers;
    TextMesh diagnostics;
    GameObject contactShadow;
    GameObject oppositeShadow;
    bool previousReset,previousBudget;
    readonly FrameTiming[] timing = new FrameTiming[1];
    readonly List<float> gpuMs = new(1024), cpuMs = new(1024);
    readonly List<float> mainMs=new(1024),renderMs=new(1024),waitMs=new(1024),workMs=new(1024),prepareMs=new(1024);
    TimingLogWriter timingWriter;
    float nextHud;
    int initialGcCollections;
    int missedFrames, measuredFrames;
    readonly List<XRDisplaySubsystem> displays=new();
    readonly List<float> xrAppMs=new(1024),xrCompositorMs=new(1024);
    readonly List<int> droppedReports=new(1024);
    float readySeconds,presentSeconds;
    int readyFrames,presenceSamples,dropSamples;
    int? reportedDrops,reportedPresents;
    float? refreshRate;
    ulong lastTimingTimestamp;

    void OnEnable() => Application.onBeforeRender += UpdatePose;
    void OnDisable() => Application.onBeforeRender -= UpdatePose;
    void Start()
    {
        sampleStart = Time.realtimeSinceStartup;
        initialGcCollections=GC.CollectionCount(0);
        timingWriter=new TimingLogWriter(Path.Combine(Application.persistentDataPath,"v4d-timing.jsonl"));
        if(OppositePlayer!=null)Application.SetStackTraceLogType(LogType.Log,StackTraceLogType.None);
        if (Rig == null) Rig = GetComponentInParent<XROrigin>();
        if (Rig != null) Rig.RequestedTrackingOriginMode = XROrigin.TrackingOriginMode.Floor;
        Debug.Log($"V4D_DEVICE graphics={SystemInfo.graphicsDeviceType} compute={SystemInfo.supportsComputeShaders} model={SystemInfo.deviceModel}");
        Debug.Log($"V4D_CAPTURE id={CaptureId} name={CaptureName} renderer={RendererBuildId} mode=6DoF_MR controls=A_play_pause,B_place_in_front,stickX_scrub,Y_active_budget");
        if(OppositePlayer!=null)Debug.Log($"V4D_CAPTURE_OPPOSITE id={OppositeCaptureId} name={OppositeCaptureName} placement={(SideBySideComparison?"side_by_side":"opposite_inward")} independent_loop={!SideBySideComparison}");
        SubsystemManager.GetSubsystems(displays);
        var label=new GameObject("Capture diagnostics");label.transform.SetParent(transform,false);
        label.transform.localPosition=new Vector3(-.30f,-.25f,.85f);
        diagnostics=label.AddComponent<TextMesh>();diagnostics.fontSize=32;diagnostics.characterSize=.007f;
        diagnostics.anchor=TextAnchor.UpperLeft;diagnostics.color=Color.white;
        var shader=Shader.Find("KrispXR/ApproximateContactShadow");
        if(shader!=null){
            contactShadow=GameObject.CreatePrimitive(PrimitiveType.Quad);contactShadow.name="Approximate floor contact (not measured lighting)";
            Destroy(contactShadow.GetComponent<Collider>());contactShadow.transform.rotation=Quaternion.Euler(90,0,0);
            contactShadow.transform.localScale=new Vector3(.65f,.4f,1);
            contactShadow.GetComponent<Renderer>().material=new Material(shader);contactShadow.SetActive(false);
            if(OppositePlayer!=null){oppositeShadow=Instantiate(contactShadow);oppositeShadow.name="Opposite approximate floor contact";Destroy(oppositeShadow.GetComponent<Collider>());}
        }
    }

    public static bool HasSixDofPose(bool tracked, InputTrackingState state) => tracked &&
        (state & (InputTrackingState.Position | InputTrackingState.Rotation)) ==
        (InputTrackingState.Position | InputTrackingState.Rotation);

    public bool ApplyTrackedPose(bool tracked, InputTrackingState state, Vector3 position, Quaternion rotation)
    {
        if (!HasSixDofPose(tracked, state)) return false;
        transform.SetLocalPositionAndRotation(position, rotation);
        return true;
    }

    void UpdatePose()
    {
        var head = InputDevices.GetDeviceAtXRNode(XRNode.Head);
        bool valid = head.TryGetFeatureValue(CommonUsages.isTracked, out bool tracked);
        valid &= head.TryGetFeatureValue(CommonUsages.trackingState, out InputTrackingState state);
        valid &= head.TryGetFeatureValue(CommonUsages.centerEyePosition, out Vector3 position);
        valid &= head.TryGetFeatureValue(CommonUsages.centerEyeRotation, out Quaternion rotation);
        poseValid = valid && ApplyTrackedPose(tracked, state, position, rotation);
    }

    public static Pose FloorPlacement(Vector3 eye, Vector3 forward, float floorY, float distance)
    {
        forward.y = 0;
        if (forward.sqrMagnitude < .001f) forward = Vector3.forward;
        forward.Normalize();
        return new Pose(new Vector3(eye.x, floorY, eye.z) + forward * Mathf.Clamp(distance, 1f, 4f),
            Quaternion.LookRotation(forward, Vector3.up));
    }

    public void PlaceInFront()
    {
        if (Player == null || Rig == null || !trackingUsable) return;
        var pose = FloorPlacement(transform.position, transform.forward, Rig.transform.position.y, PlacementDistance);
        if(SideBySideComparison)pose=ComparisonPlacement(transform.position,transform.forward,Rig.transform.position.y,PlacementDistance,ComparisonSpacing,false);
        Player.transform.SetPositionAndRotation(pose.position+Vector3.up*FloorOffset, pose.rotation);
        Player.transform.localScale=Vector3.one*SubjectScale;
        if(contactShadow!=null)contactShadow.transform.position=pose.position+Vector3.up*.005f;
        if(OppositePlayer!=null){
            var opposite=FloorPlacement(transform.position,-transform.forward,Rig.transform.position.y,PlacementDistance);
            if(SideBySideComparison)opposite=ComparisonPlacement(transform.position,transform.forward,Rig.transform.position.y,PlacementDistance,ComparisonSpacing,true);
            OppositePlayer.transform.SetPositionAndRotation(opposite.position+Vector3.up*FloorOffset,opposite.rotation);
            OppositePlayer.transform.localScale=Vector3.one*SubjectScale;
            if(oppositeShadow!=null)oppositeShadow.transform.position=opposite.position+Vector3.up*.005f;
        }
        if(ArtPlayer!=null){
            var art=FloorPlacement(transform.position,Quaternion.Euler(0,90,0)*transform.forward,Rig.transform.position.y,PlacementDistance);
            ArtPlayer.transform.SetPositionAndRotation(art.position+Vector3.up*FloorOffset,art.rotation);
            ArtPlayer.transform.localScale=Vector3.one*SubjectScale;
        }
        placed = true;
        Debug.Log($"V4D_PLACED position={pose.position} yaw={pose.rotation.eulerAngles.y:F1} floorMode={Rig.CurrentTrackingOriginMode}");
    }

    public static Pose ComparisonPlacement(Vector3 eye,Vector3 forward,float floorY,float distance,float spacing,bool right)
    {
        var pose=FloorPlacement(eye,forward,floorY,distance);
        pose.position+=pose.rotation*Vector3.right*(Mathf.Clamp(spacing,1f,3f)*.5f)*(right?1:-1);
        return pose;
    }

    void OnApplicationFocus(bool focused)
    {
        // Keep partial intervals when the headset sleeps; don't erase evidence.
        if(sampleFrames>0)ReportTiming(Time.realtimeSinceStartup-sampleStart,Rig!=null&&Rig.CurrentTrackingOriginMode==TrackingOriginModeFlags.Floor);
        sampleStart = Time.realtimeSinceStartup; sampleFrames = 0;
        ResetTiming();
        if (!focused) SetTrackingUsable(false);
        Debug.Log($"V4D_FOCUS {focused}");
    }

    void SetTrackingUsable(bool usable)
    {
        if (Player == null) return;
        if (volumeRenderers == null && Player.PointCount > 0)
        {
            volumeRenderers = Players.SelectMany(p=>p.GetComponentsInChildren<Renderer>()).ToArray();
            foreach (var renderer in volumeRenderers) renderer.enabled = false;
        }
        Player.RenderingEnabled=usable;
        if(OppositePlayer!=null)OppositePlayer.RenderingEnabled=usable;
        if(ArtPlayer!=null)ArtPlayer.RenderingEnabled=usable;
        if (usable == trackingUsable) return;
        trackingUsable = usable;
        if(contactShadow!=null)contactShadow.SetActive(usable);
        if(oppositeShadow!=null)oppositeShadow.SetActive(usable);
        if (usable)
        {
            if (!placed) PlaceInFront();
            if (resumePlayback) SetPlaying(true);
        }
        else { resumePlayback = Player.IsPlaying; SetPlaying(false); }
        if (volumeRenderers != null)
            foreach (var renderer in volumeRenderers) renderer.enabled = usable && placed;
        Debug.Log($"V4D_TRACKING sixDof={usable} floorMode={Rig?.CurrentTrackingOriginMode}");
    }

    public void SetPlaying(bool playing){
        if(playing&&SideBySideComparison&&Player!=null&&OppositePlayer!=null)OppositePlayer.Seek(Player.TimeSeconds);
        foreach(var p in Players){if(playing)p.Play();else p.Pause();}
    }
    public void SeekBy(float seconds){SetPlaying(false);foreach(var p in Players)p.Seek(p.TimeSeconds+seconds);}
    public void SetBudget(int budget){if(Player!=null)Player.SetActiveBudget(Math.Max(budget,MinimumActiveBudget));if(OppositePlayer!=null)OppositePlayer.SetActiveBudget(Math.Max(budget,OppositeMinimumActiveBudget));}

    void Update()
    {
        UpdatePose();
        // Never silently fall back to a head-locked or rotation-only capture.
        bool floor = Rig != null && Rig.CurrentTrackingOriginMode == TrackingOriginModeFlags.Floor;
        bool ready = poseValid && floor && Application.isFocused && XRSettings.isDeviceActive && Player != null && HasLoadedCapture;
        if(SideBySideComparison)ready &= Player!=null&&Player.PointCount>0&&OppositePlayer!=null&&OppositePlayer.PointCount>0;
        if (XRSettings.isDeviceActive) PXR_Manager.EnableVideoSeeThrough = true;
        SetTrackingUsable(ready);
        var hand = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
        hand.TryGetFeatureValue(CommonUsages.primaryButton, out bool play);
        hand.TryGetFeatureValue(CommonUsages.secondaryButton, out bool place);
        if (ready && play && !previousPlay) SetPlaying(!Player.IsPlaying);
        if (ready && place && !previousPlace) PlaceInFront();
        previousPlay = play; previousPlace = place;
        var left=InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
        left.TryGetFeatureValue(CommonUsages.primaryButton,out bool reset);
        if(ready&&reset&&!previousReset){FloorOffset=0;SubjectScale=1;PlaceInFront();}
        previousReset=reset;
        left.TryGetFeatureValue(CommonUsages.secondaryButton,out bool budgetButton);
        if(ready&&budgetButton&&!previousBudget){
            SetBudget(Player.ActiveBudget==32768?65536:Player.ActiveBudget==65536?131072:32768);
            ResetTiming();sampleStart=Time.realtimeSinceStartup;sampleFrames=0;
            Debug.Log($"V4D_BUDGET {Player.ActiveBudget} stored={Player.PointCount}");
        }
        previousBudget=budgetButton;
        if(ready&&left.TryGetFeatureValue(CommonUsages.primary2DAxis,out var adjust)&&(Mathf.Abs(adjust.x)>.25f||Mathf.Abs(adjust.y)>.25f)){
            float old=FloorOffset;
            if(Mathf.Abs(adjust.y)>.25f)FloorOffset=Mathf.Clamp(FloorOffset+adjust.y*Time.deltaTime*.15f,-.5f,.5f);
            if(Mathf.Abs(adjust.x)>.25f)SubjectScale=Mathf.Clamp(SubjectScale+adjust.x*Time.deltaTime*.15f,.5f,1.5f);
            foreach(var p in Players){p.transform.position+=Vector3.up*(FloorOffset-old);p.transform.localScale=Vector3.one*SubjectScale;}
        }
        if (ready && hand.TryGetFeatureValue(CommonUsages.primary2DAxis, out var axis) && Mathf.Abs(axis.x) > .2f)
        { SeekBy(axis.x * Time.deltaTime); }
        FrameTimingManager.CaptureFrameTimings();
        if(ready&&FrameTimingManager.GetLatestTimings(1,timing)>0&&timing[0].frameStartTimestamp!=lastTimingTimestamp){
            lastTimingTimestamp=timing[0].frameStartTimestamp;
            if(timing[0].gpuFrameTime>0)gpuMs.Add((float)timing[0].gpuFrameTime);
            if(timing[0].cpuFrameTime>0)cpuMs.Add((float)timing[0].cpuFrameTime);
            if(timing[0].cpuMainThreadFrameTime>0){
                mainMs.Add((float)timing[0].cpuMainThreadFrameTime);
                waitMs.Add((float)timing[0].cpuMainThreadPresentWaitTime);
                workMs.Add((float)Math.Max(0,timing[0].cpuMainThreadFrameTime-timing[0].cpuMainThreadPresentWaitTime));
            }
            if(timing[0].cpuRenderThreadFrameTime>0)renderMs.Add((float)timing[0].cpuRenderThreadFrameTime);
            measuredFrames++;if(Time.unscaledDeltaTime>1.5f/72)missedFrames++;
        }
        if(ready){
            readyFrames++;readySeconds+=Time.unscaledDeltaTime;
            prepareMs.Add((Player?.LastPreparationMs??0)+(OppositePlayer?.LastPreparationMs??0));
            var head=InputDevices.GetDeviceAtXRNode(XRNode.Head);
            if(head.TryGetFeatureValue(CommonUsages.userPresence,out bool present)){presenceSamples++;if(present)presentSeconds+=Time.unscaledDeltaTime;}
            XRDisplaySubsystem display=null;for(int i=0;i<displays.Count;i++)if(displays[i].running){display=displays[i];break;}
            if(display!=null){
                if(display.TryGetAppGPUTimeLastFrame(out float app)&&app>0)xrAppMs.Add(app*1000);
                if(display.TryGetCompositorGPUTimeLastFrame(out float compositor)&&compositor>0)xrCompositorMs.Add(compositor*1000);
                if(display.TryGetDroppedFrameCount(out int drops)){reportedDrops=drops;dropSamples++;droppedReports.Add(drops);}
                if(display.TryGetFramePresentCount(out int presents))reportedPresents=presents;
                if(display.TryGetDisplayRefreshRate(out float hz)&&hz>0)refreshRate=hz;
            }
        }
        if(diagnostics!=null&&Time.unscaledTime>=nextHud){
            nextHud=Time.unscaledTime+.25f;
            string label=$"Fidelity Lab {RendererBuildId} · R{QualityRevision} · {GeometryProvider}\n{CaptureName}\n{CaptureId} · {Player?.PointCount:N0} stored / {Player?.ActiveCount:N0} active\nBudget {Player?.ActiveBudget:N0} · floor {FloorOffset:F2}m · scale {SubjectScale:F2}\nA play · B place · right stick scrub\nLeft stick: height / scale · X reset · Y budget\n{Player?.LastError}";
            if(SideBySideComparison)label="RESEARCH A/B — Left: Fidelity · Right: SHARP\n"+label;
            if(OppositePlayer!=null)label+=$"\n{(SideBySideComparison?"Right":"Opposite")}: {OppositeCaptureName}\n{OppositeCaptureId} · {OppositePlayer.PointCount:N0} stored / {OppositePlayer.ActiveCount:N0} active · budget {OppositePlayer.ActiveBudget:N0}\n{OppositePlayer.LastError}";
            if(Player!=null&&Player.PointCount==0||OppositePlayer!=null&&OppositePlayer.PointCount==0)label="CAPTURE LOAD ERROR — see details below\n"+label;
            if(timingWriter?.Error!=null)label+="\nTiming log error: "+timingWriter.Error;
            if(diagnostics.text!=label)diagnostics.text=label;
        }
        // Real timing is reported only when provided by the platform. Update FPS
        // and CPU scheduling gaps must not be passed off as compositor timings.
        sampleFrames++;
        float elapsed = Time.realtimeSinceStartup - sampleStart;
        if (elapsed >= 10)
        {
            ReportTiming(elapsed,floor);
        }
    }
    void ReportTiming(float elapsed,bool floor)
    {
            if(ArtPlayer!=null)Debug.Log($"V4D_PLAYBACK_ART points={ArtPlayer.PointCount} active={ArtPlayer.ActiveCount} playing={ArtPlayer.IsPlaying} error={ArtPlayer.LastError}");
            Debug.Log($"V4D_PLAYBACK capture={CaptureId} points={Player?.PointCount} time={Player?.TimeSeconds:F3} playing={Player?.IsPlaying} error={Player?.LastError} xrActive={XRSettings.isDeviceActive} sixDof={trackingUsable} floor={floor} passthroughRequested={PXR_Manager.EnableVideoSeeThrough} head={transform.position} volume={Player?.transform.position} eye={XRSettings.eyeTextureWidth}x{XRSettings.eyeTextureHeight} updateFps={sampleFrames / elapsed:F1} focused={Application.isFocused}");
            if(OppositePlayer!=null)Debug.Log($"V4D_PLAYBACK_OPPOSITE capture={OppositeCaptureId} points={OppositePlayer.PointCount} active={OppositePlayer.ActiveCount} time={OppositePlayer.TimeSeconds:F3} playing={OppositePlayer.IsPlaying} error={OppositePlayer.LastError} volume={OppositePlayer.transform.position}");
            sampleFrames = 0; sampleStart = Time.realtimeSinceStartup;
            string metrics=$"{{\"capture\":\"{CaptureId}\",\"build\":\"{RendererBuildId}\",\"utc\":\"{DateTime.UtcNow:O}\",\"interval_s\":{Number(elapsed)},\"ready_s\":{Number(readySeconds)},\"presence_s\":{(presenceSamples>0?Number(presentSeconds):"null")},\"ready_frames\":{readyFrames},\"refresh_hz\":{Number(refreshRate)},\"xr_app_gpu_p99_ms\":{Percentile(xrAppMs)},\"xr_compositor_gpu_p99_ms\":{Percentile(xrCompositorMs)},\"xr_dropped_last_report\":{(reportedDrops?.ToString()??"null")},\"xr_present_last_report\":{(reportedPresents?.ToString()??"null")},\"xr_drop_samples\":{dropSamples},\"gpu_p99_ms\":{Percentile(gpuMs)},\"cpu_p99_ms\":{Percentile(cpuMs)},\"samples\":{measuredFrames},\"cpu_schedule_gaps\":{missedFrames},\"six_dof\":{trackingUsable.ToString().ToLowerInvariant()},\"active\":{Player?.ActiveCount??0},\"budget\":{Player?.ActiveBudget??0}}}";
            Debug.Log("V4D_TIMING "+metrics);
            // Preserve every provider report; do not assume a cumulative vs.
            // per-update counter convention and silently miscount missed frames.
            metrics=metrics.Substring(0,metrics.Length-1)+",\"xr_dropped_reports\":["+string.Join(",",droppedReports)+"]}";
            metrics=metrics.Substring(0,metrics.Length-1)+$",\"cpu_main_p99_ms\":{Percentile(mainMs)},\"cpu_render_p99_ms\":{Percentile(renderMs)},\"cpu_present_wait_p99_ms\":{Percentile(waitMs)},\"cpu_main_minus_present_wait_p99_ms\":{Percentile(workMs)},\"stereo_prepare_cpu_p99_ms\":{Percentile(prepareMs)},\"gc_collections\":{GC.CollectionCount(0)-initialGcCollections},\"telemetry_dropped\":{timingWriter?.Dropped??0},\"primary_index_uploads\":{Player?.TemporalUploadCount??0},\"opposite_index_uploads\":{OppositePlayer?.TemporalUploadCount??0}}}";
            metrics=metrics.Substring(0,metrics.Length-1)+$",\"primary_coarse_skipped_frames\":{Player?.CoarseSkippedFrames??0},\"opposite_coarse_skipped_frames\":{OppositePlayer?.CoarseSkippedFrames??0},\"primary_prepare_dispatches\":{Player?.LastPreparationDispatches??0},\"opposite_prepare_dispatches\":{OppositePlayer?.LastPreparationDispatches??0}}}";
            timingWriter?.Write(metrics);
            ResetTiming();
    }
    static string Percentile(List<float> values){if(values.Count==0)return "null";values.Sort();return values[Mathf.Min(values.Count-1,Mathf.CeilToInt(values.Count*.99f)-1)].ToString("F3",System.Globalization.CultureInfo.InvariantCulture);}
    static string Number(float? value)=>value?.ToString("F3",System.Globalization.CultureInfo.InvariantCulture)??"null";
    void ResetTiming(){gpuMs.Clear();cpuMs.Clear();mainMs.Clear();renderMs.Clear();waitMs.Clear();workMs.Clear();prepareMs.Clear();xrAppMs.Clear();xrCompositorMs.Clear();droppedReports.Clear();measuredFrames=missedFrames=readyFrames=presenceSamples=dropSamples=0;readySeconds=presentSeconds=0;reportedDrops=reportedPresents=null;refreshRate=null;initialGcCollections=GC.CollectionCount(0);}
    void OnDestroy(){timingWriter?.Complete();if(oppositeShadow!=null)Destroy(oppositeShadow);if(contactShadow!=null){Destroy(contactShadow.GetComponent<Renderer>().material);Destroy(contactShadow);}}
}
