using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.XR.Management;
using Unity.XR.PXR;
using Unity.XR.CoreUtils;
using UnityEngine.XR;
using System.Security.Cryptography;
using KrispXR.Volumetric4D;

public static class ValidateCapture
{
    [Serializable] sealed class CaptureManifest { public string model_sha256; public int export_points; public int active_budget=65536; public int quality_revision; public string geometry_provider="smplx"; }
    [Serializable] sealed class CaptureIdentity { public string id; public string name; }
    static void Check(bool value,string name){if(!value)throw new Exception("Verification failed: "+name);Debug.Log("V4D_PASS "+name);}
    static bool ExplicitPair=>!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("V4D_OPPOSITE_CAPTURE_FOLDER"));
    static bool Comparison=>Environment.GetEnvironmentVariable("V4D_SHARP_COMPARISON")=="1";
    static bool DualCapture=>ExplicitPair||Environment.GetEnvironmentVariable("V4D_DUAL_CAPTURE")=="1";
    static bool SingleCapture=>!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("V4D_SINGLE_CAPTURE_FOLDER"));
    static string CaptureFolder {
        get {
            if(!SingleCapture)return DualCapture?"Assets/LabCaptures/Primary":"Assets/Capture";
            var folder=Environment.GetEnvironmentVariable("V4D_SINGLE_CAPTURE_FOLDER");
            Check(Environment.GetEnvironmentVariable("V4D_CANDIDATE_BUILD")=="1"&&(!DualCapture||ExplicitPair),"capture override is Lab-only");
            Check(System.Text.RegularExpressions.Regex.IsMatch(folder,@"\AAssets/SingleCaptures/[a-f0-9]{12}\z"),"single capture path is scoped");
            return folder;
        }
    }
    static string OppositeFolder {
        get {
            if(!ExplicitPair)return "Assets/LabCaptures/Opposite";
            var folder=Environment.GetEnvironmentVariable("V4D_OPPOSITE_CAPTURE_FOLDER");
            Check(SingleCapture&&Environment.GetEnvironmentVariable("V4D_CANDIDATE_BUILD")=="1","explicit pair is Lab-only");
            Check(System.Text.RegularExpressions.Regex.IsMatch(folder,@"\AAssets/SingleCaptures/[a-f0-9]{12}\z")&&folder!=CaptureFolder,"opposite capture path is scoped and distinct");
            return folder;
        }
    }
    static CaptureIdentity CheckCapture(string folder=null)
    {
        folder=folder??CaptureFolder;
        var bytes=File.ReadAllBytes(folder+"/model.bytes");
        var manifest=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(folder+"/manifest.json"));
        var identity=JsonUtility.FromJson<CaptureIdentity>(File.ReadAllText(folder+"/identity.json"));
        using var sha=SHA256.Create();
        Check(BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant()==manifest.model_sha256,"capture SHA256 matches bundle");
        Check(new NativeClip(bytes).Count==manifest.export_points,"capture count matches bundle");
        Check(!string.IsNullOrWhiteSpace(identity.id)&&!string.IsNullOrWhiteSpace(identity.name),"capture identity present");
        Debug.Log($"V4D_BUILD_CAPTURE {identity.id} {identity.name} sha256={manifest.model_sha256}");
        return identity;
    }
    static void MixedRealityChecks()
    {
        var left=HeadsetPlayback.ComparisonPlacement(new Vector3(0,1.7f,0),Vector3.forward,0,2.5f,1.5f,false);
        var right=HeadsetPlayback.ComparisonPlacement(new Vector3(0,1.7f,0),Vector3.forward,0,2.5f,1.5f,true);
        Check(Vector3.Distance(left.position,new Vector3(-.75f,0,2.5f))<.001f&&Vector3.Distance(right.position,new Vector3(.75f,0,2.5f))<.001f,"comparison left/right floor placement");
        Check(Quaternion.Angle(left.rotation,right.rotation)<.001f,"comparison shares viewing direction");
        var both=InputTrackingState.Position|InputTrackingState.Rotation;
        Check(HeadsetPlayback.HasSixDofPose(true,both),"6DoF accepted");
        Check(!HeadsetPlayback.HasSixDofPose(true,InputTrackingState.Rotation),"3DoF rejected");
        Check(!HeadsetPlayback.HasSixDofPose(false,both),"lost tracking rejected");
        var pose=HeadsetPlayback.FloorPlacement(new Vector3(1,1.7f,2),new Vector3(1,-1,0),.2f,2);
        Check(Vector3.Distance(pose.position,new Vector3(3,.2f,2))<1e-5,"placement is horizontal and on floor");
        Check(Vector3.Dot(pose.rotation*Vector3.forward,Vector3.right)>.999f,"placement follows head yaw");
        Check(HeadsetPlayback.FloorPlacement(Vector3.zero,Vector3.up,0,2).position==Vector3.forward*2,"vertical gaze has finite fallback");
        var opposite=HeadsetPlayback.FloorPlacement(new Vector3(1,1.7f,2),new Vector3(-1,1,0),.2f,2);
        Check(Mathf.Abs(Vector3.Distance(pose.position,opposite.position)-4)<1e-5,"opposite pieces four metres apart");
        Check(Vector3.Dot(pose.rotation*Vector3.back,(opposite.position-pose.position).normalized)>.999f&&
              Vector3.Dot(opposite.rotation*Vector3.back,(pose.position-opposite.position).normalized)>.999f,"captured front sides face inward");
        var head=new GameObject("Pose test");var controller=head.AddComponent<HeadsetPlayback>();
        var capture=new GameObject("World fixed test");capture.transform.position=pose.position;
        Check(controller.ApplyTrackedPose(true,both,new Vector3(.25f,1.6f,0),Quaternion.Euler(0,30,0)),"tracked pose applied");
        Check(head.transform.localPosition.x==.25f&&Quaternion.Angle(head.transform.localRotation,Quaternion.Euler(0,30,0))<.01f,"head translation and rotation applied");
        Check(capture.transform.position==pose.position&&!capture.transform.IsChildOf(head.transform),"capture stays world fixed when head moves");
        Check(!controller.ApplyTrackedPose(true,InputTrackingState.Rotation,Vector3.zero,Quaternion.identity)&&head.transform.localPosition.x==.25f,"invalid pose preserves last head pose");
        controller.Player=capture.AddComponent<VolumetricPlayer>();
        var second=new GameObject("Opposite test");controller.OppositePlayer=second.AddComponent<VolumetricPlayer>();
        controller.SetPlaying(true);Check(controller.Players.Count()==2&&controller.Players.All(p=>p.IsPlaying),"both pieces play");
        controller.SetPlaying(false);Check(controller.Players.All(p=>!p.IsPlaying),"both pieces pause");
        UnityEngine.Object.DestroyImmediate(second);
        UnityEngine.Object.DestroyImmediate(head);UnityEngine.Object.DestroyImmediate(capture);
    }
    static byte[] Synthetic(int count=7,bool sparse=false)
    {
        using var stream=new MemoryStream();using var w=new BinaryWriter(stream);
        w.Write(System.Text.Encoding.ASCII.GetBytes("V4DGS001"));w.Write(1);w.Write(count);w.Write(1);w.Write(28);w.Write(24f);w.Write(2f);
        for(int i=0;i<count;i++){var r=new float[28];int j=i%7;r[0]=(j%4-1.5f)*.12f;r[1]=(j/4-.5f)*.16f;r[2]=j*.01f;r[3]=.1f;r[9]=1;
            r[10]=r[11]=.05f;r[12]=.01f;r[13]=.85f;r[14]=.4f;r[15]=.2f;r[25]=.8f;r[26]=sparse?(i%100)*.02f:1;r[27]=sparse?.001f:1;foreach(var v in r)w.Write(v);}
        return stream.ToArray();
    }
    public static void CompileCheck()
    {
        MixedRealityChecks();
        Check(VolumetricPlayer.FirstBufferRows(1200000,134217728)==600000,"1.2M master partitions below measured Pico 128 MiB binding limit");
        Check(VolumetricPlayer.FirstBufferRows(1,134217728)==1,"single-row partition has nonempty first buffer");
        bool tooSmall=false;try{VolumetricPlayer.FirstBufferRows(1200000,1024);}catch(NotSupportedException){tooSmall=true;}
        Check(tooSmall,"insufficient device binding limit rejected explicitly");
        Directory.CreateDirectory("Builds");var bytes=Synthetic();var clip=new NativeClip(bytes);
        Check(clip.Count==7&&clip.Fps==24&&clip.Duration==2,"header");
        Check(Mathf.Abs(clip.Position(0,1).x-clip.Position(0,0).x-.1f)<1e-6,"continuous motion");
        Check(Mathf.Abs(clip.Opacity(0,1)-.8f)<1e-6,"temporal opacity");
        Check(clip.Position(6,1).z<0,"handedness conversion");
        var temporalClip=new NativeClip(Synthetic(100,true));var temporal=new TemporalIndex(temporalClip);
        for(int tick=0;tick<2000;tick++){
            int bin=temporal.Bin(tick*.001f);
            if(!temporal.At(tick*.001f).SequenceEqual(temporal.CandidateIds.Skip(temporal.Offset(bin)).Take(temporal.Count(bin))))throw new Exception("Resident temporal range mismatch");
        }
        Check(true,"resident temporal ranges match all 2000 sampled membership sets");
        for(int tick=0;tick<2000;tick++)for(int i=0;i<temporalClip.Count;i++)
            if(temporalClip.Opacity(i,tick*.001f)>=TemporalIndex.AlphaCutoff&&!temporal.At(tick*.001f).Contains((uint)i))
                throw new Exception("Temporal index false negative");
        Check(temporal.MaxCandidates<temporalClip.Count,"continuous temporal support indexed without whole-recording scan");
        string timingPath=Path.GetFullPath("Builds/timing-writer-test.jsonl");if(File.Exists(timingPath))File.Delete(timingPath);
        var writer=new TimingLogWriter(timingPath);writer.Write("{\"test\":1}");writer.Write("{\"test\":2}");
        Check(writer.Complete().Wait(5000)&&writer.Error==null&&File.ReadAllLines(timingPath).Length==2,"bounded background timing writer drains complete records");
        foreach(var malformed in new[]{bytes.Take(31).ToArray(),bytes.Concat(new byte[4]).ToArray()})
        {bool rejected=false;try{new NativeClip(malformed);}catch(InvalidDataException){rejected=true;}Check(rejected,"malformed rejected");}
        var nan=(byte[])bytes.Clone();Buffer.BlockCopy(BitConverter.GetBytes(float.NaN),0,nan,32,4);
        bool invalid=false;try{new NativeClip(nan);}catch(InvalidDataException){invalid=true;}Check(invalid,"NaN rejected");
        var shader=Shader.Find("KrispXR/Native4DGaussian");Check(shader!=null,"shader imported");
        var errors=ShaderUtil.GetShaderMessages(shader).Where(m=>m.severity.ToString()=="Error").ToArray();
        Check(errors.Length==0,"shader import errors: "+string.Join(";",errors.Select(m=>m.message)));
        File.WriteAllText("Builds/compile-check.txt","PASS: header, continuous motion, temporal alpha, coordinate reflection, malformed/NaN rejection, shader import.\n");
    }
    public static void RenderCheck()
    {
        CompileCheck();RunRenderCheck(false);RunRenderCheck(true);
        if(DualCapture)RunDualRenderCheck();
    }
    static void Render(Camera camera,RenderTexture target,bool urp){
        if(urp)RenderPipeline.SubmitRenderRequest(camera,new UniversalRenderPipeline.SingleCameraRequest{destination=target});
        else camera.Render();
    }
    static void RunRenderCheck(bool urp)
    {
        Debug.Log("V4D_RENDER_PATH "+(urp?"URP source-color composite":"Built-in legacy direct"));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        GraphicsSettings.defaultRenderPipeline=null;QualitySettings.renderPipeline=null;
        if(urp){
            var renderer=ScriptableObject.CreateInstance<UniversalRendererData>();
            renderer.rendererFeatures.Add(ScriptableObject.CreateInstance<FidelityRendererFeature>());
            var pipeline=UniversalRenderPipelineAsset.Create(renderer);pipeline.msaaSampleCount=1;pipeline.supportsHDR=false;
            GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
        }
        var camera=new GameObject("Validation camera").AddComponent<Camera>();camera.tag="MainCamera";
        camera.transform.position=new Vector3(0,0,-2);camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=Color.black;
        var obj=new GameObject("Synthetic volume");var player=obj.AddComponent<VolumetricPlayer>();player.PlayOnAwake=false;
        player.ViewCamera=camera;player.Load(Synthetic());player.Seek(1);
        var order=player.ReadOrderForTest();var clip=new NativeClip(Synthetic());
        Check(order.Length==8&&order[7]==uint.MaxValue,"non-power-of-two padding");
        Check(order.Take(clip.Count).Contains(0u)&&order.Take(clip.Count).Contains((uint)(clip.Count-1)),"GPU accesses both data partitions");
        var view=camera.worldToCameraMatrix;for(int i=1;i<clip.Count;i++)Check(
            view.MultiplyPoint(clip.Position((int)order[i-1],1)).z<=view.MultiplyPoint(clip.Position((int)order[i],1)).z,"GPU depth order "+i);
        var rt=new RenderTexture(512,512,24,RenderTextureFormat.ARGB32);camera.targetTexture=rt;Render(camera,rt,urp);
        RenderTexture.active=rt;var tex=new Texture2D(512,512,TextureFormat.RGBA32,false);tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();
        int lit=tex.GetPixels32().Count(c=>c.r>30);Check(lit>500&&lit<100000,"actual raster pixels "+lit);
        File.WriteAllBytes("Builds/synthetic-render.png",tex.EncodeToPNG());
        // Passthrough composites the eye texture, including its alpha. Verify
        // correct coverage and identical RGB to the original opaque-black view.
        var opaque=tex.GetPixels32();camera.backgroundColor=Color.clear;Render(camera,rt,urp);
        tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();var transparent=tex.GetPixels32();
        Check(transparent[0].a==0,"empty pixels remain transparent for passthrough");
        Check(transparent.Count(c=>c.a>0)>500,"splat coverage reaches passthrough alpha");
        Check(transparent.Select((c,i)=>Mathf.Abs(c.r-opaque[i].r)).Max()<=1,"MR blend preserves opaque RGB");
        // Readback stores encoded RGB, while alpha remains linear.
        float red=QualitySettings.activeColorSpace==ColorSpace.Linear?Mathf.GammaToLinearSpace(.85f):.85f;
        float maxAlphaError=0;
        foreach(var c in transparent)if(c.a>16&&c.a<230)
        {float r=c.r/255f;if(QualitySettings.activeColorSpace==ColorSpace.Linear)r=Mathf.GammaToLinearSpace(r);maxAlphaError=Mathf.Max(maxAlphaError,Mathf.Abs(r/red-c.a/255f));}
        Check(maxAlphaError<.035f,"alpha-over coverage, not squared alpha: "+maxAlphaError);
        camera.backgroundColor=Color.black;
        var blocker=GameObject.CreatePrimitive(PrimitiveType.Cube);blocker.transform.position=new Vector3(0,0,-1);blocker.transform.localScale=new Vector3(1,1,.1f);
        var black=new Material(Shader.Find("Unlit/Color"));black.color=Color.black;blocker.GetComponent<Renderer>().sharedMaterial=black;
        Render(camera,rt,urp);tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();
        Check(tex.GetPixels32().Count(c=>c.r>30)<lit/10,"opaque geometry occludes splats");
        UnityEngine.Object.DestroyImmediate(blocker);UnityEngine.Object.DestroyImmediate(black);
        player.Seek(-1);Check(player.TimeSeconds==0,"negative seek clamped");
        player.Seek(999);Check(player.TimeSeconds==2,"end seek clamped");
        var left=Matrix4x4.Rotate(Quaternion.Euler(0,25,0))*camera.worldToCameraMatrix;
        var right=Matrix4x4.Rotate(Quaternion.Euler(0,-25,0))*camera.worldToCameraMatrix;
        player.Seek(1);player.PrepareFrame(camera,left,right);
        var lo=player.ReadOrderForTest(0);var ro=player.ReadOrderForTest(1);
        Check(!lo.SequenceEqual(ro),"independent left/right depth ordering");
        foreach(var pair in new[]{(lo,left),(ro,right)})for(int i=1;i<clip.Count;i++)
            Check(pair.Item2.MultiplyPoint(clip.Position((int)pair.Item1[i-1],1)).z<=pair.Item2.MultiplyPoint(clip.Position((int)pair.Item1[i],1)).z,"stereo depth monotonic");
        player.Load(Synthetic(100000,true));player.Seek(1);var largeOrder=player.ReadOrderForTest();
        Check(player.PointCount==100000&&player.ActiveCount==1000&&!player.Overflowed,"100K stored / 1K active, full master retained");
        Check(largeOrder.Take(1000).Distinct().Count()==1000,"cross-block merge retains every active ID exactly once");
        var largeClip=new NativeClip(Synthetic(100000,true));
        Check(Enumerable.Range(1,999).All(i=>camera.worldToCameraMatrix.MultiplyPoint(largeClip.Position((int)largeOrder[i-1],1)).z<=
            camera.worldToCameraMatrix.MultiplyPoint(largeClip.Position((int)largeOrder[i],1)).z),"cross-block merge is globally depth sorted");
        player.Seek(1.01f);player.ReadOrderForTest();Check(player.ActiveCount==0&&player.ReadDrawArgumentsForTest()[1]==0,"empty temporal interval draws nothing");
        player.Load(Synthetic(65537));player.Seek(1);player.ReadOrderForTest();
        Check(player.Overflowed&&player.ReadDrawArgumentsForTest()[1]==0,"budget overflow fails visibly, no arbitrary pruning");
        player.SetActiveBudget(131072);player.ReadOrderForTest();
        Check(!player.Overflowed&&player.ReadDrawArgumentsForTest()[1]==65537,"active budget changes without reloading or pruning master");
        // Exercise both merge directions and odd/even final-buffer parity.
        foreach(int count in new[]{257,513,4097,32769,65537}){
            byte[] testBytes=Synthetic(count);var sortClip=new NativeClip(testBytes);player.Load(testBytes);player.Seek(1);
            foreach(float time in new[]{1f,.7f,1.5f,.02f,1f}){
                player.Seek(time);player.PrepareFrame(camera,left,right);
                foreach(var eye in new[]{(0,left),(1,right)}){
                    var actual=player.ReadOrderForTest(eye.Item1).Take(count).ToArray();
                    var expected=Enumerable.Range(0,count).OrderBy(i=>eye.Item2.MultiplyPoint(sortClip.Position(i,time)).z).ThenBy(i=>i).Select(i=>(uint)i);
                    Check(actual.SequenceEqual(expected),$"resident stable stereo merge count={count} eye={eye.Item1} time={time}");
                }
            }
            Check(player.TemporalUploadCount==1,"seeks and frame preparation never upload temporal IDs again");
        }
        player.SetActiveBudget(65536);
        // A/B against the unchanged per-splat GPU culler. Test both projections,
        // rapid turns, nonuniform transforms, continuous time and one-eye visibility.
        player.Load(Synthetic(257));int skipped=0;
        for(int step=0;step<96;step++){
            camera.orthographic=step%2==0;camera.orthographicSize=1;
            camera.transform.position=new Vector3(0,0,-2);
            camera.transform.rotation=Quaternion.Euler(0,step*15,0);
            player.transform.localScale=new Vector3(1,.8f,1.2f);
            var a=camera.worldToCameraMatrix*player.transform.localToWorldMatrix;
            var b=Matrix4x4.Rotate(Quaternion.Euler(0,step%3==0?65:0,0))*a;
            player.EnableCoarseCulling=false;player.Seek((step%17)*.117f);player.PrepareFrame(camera,a,b);
            var expected=player.ReadOrderForTest().Where(id=>id!=uint.MaxValue).ToArray();
            player.EnableCoarseCulling=true;player.PrepareFrame(camera,a,b);
            var actual=player.ReadOrderForTest().Where(id=>id!=uint.MaxValue).ToArray();
            Check(actual.SequenceEqual(expected),"coarse stereo culling preserves IDs and ordering "+step);
            if(player.SkippedOutsideView){skipped++;Check(player.LastPreparationDispatches==0&&player.ReadDrawArgumentsForTest()[1]==0,"hidden volume emits no compute or draw work");}
        }
        Check(skipped>0,"coarse rejection actually skips offscreen preparation");
        player.transform.localScale=Vector3.one;camera.orthographic=false;camera.transform.rotation=Quaternion.identity;
        player.EnableCoarseCulling=false;
        player.Load(Synthetic());camera.transform.position=new Vector3(0,0,5);player.PrepareFrame(camera);player.ReadOrderForTest();
        Check(player.ActiveCount==0,"behind-camera / near-plane culling");
        camera.transform.position=new Vector3(0,0,-2);
        CheckCapture();player.ActiveBudget=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(CaptureFolder+"/manifest.json")).active_budget;
        player.Load(File.ReadAllBytes(CaptureFolder+"/model.bytes"));player.Pause();player.Seek(.563f);
        camera.transform.position=new Vector3(0,1,-3);camera.transform.LookAt(new Vector3(0,1,0));player.PrepareFrame(camera);Render(camera,rt,urp);
        tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();File.WriteAllBytes("Builds/capture-render.png",tex.EncodeToPNG());
        Check(tex.GetPixels32().Count(c=>c.r>30)>100,"actual capture raster pixels");
        Check(player.PointCount<=NativeClip.MaximumStoredPoints&&player.PointCount>0,"actual export parsed independently of active budget");
        // Edit-mode tests invoke cleanup explicitly; OnDisable is a play-mode callback.
        player.Unload();Check(player.PointCount==0,"explicit GPU resource cleanup");
        camera.targetTexture=null;RenderTexture.active=null;rt.Release();UnityEngine.Object.DestroyImmediate(rt);UnityEngine.Object.DestroyImmediate(tex);
        File.WriteAllText("Builds/render-check.txt","PASS: real GPU sort, padding, covariance raster, opaque occlusion, seek bounds, native capture load/render, explicit cleanup.\n");
    }
    static void RunDualRenderCheck()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var renderer=ScriptableObject.CreateInstance<UniversalRendererData>();
        renderer.rendererFeatures.Add(ScriptableObject.CreateInstance<FidelityRendererFeature>());
        var pipeline=UniversalRenderPipelineAsset.Create(renderer);pipeline.msaaSampleCount=1;pipeline.supportsHDR=false;
        GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
        var camera=new GameObject("Two-piece camera").AddComponent<Camera>();camera.tag="MainCamera";
        camera.transform.position=new Vector3(0,1,0);camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=Color.clear;
        var controller=camera.gameObject.AddComponent<HeadsetPlayback>();
        var folders=new[]{CaptureFolder,OppositeFolder};var players=new VolumetricPlayer[2];
        for(int i=0;i<2;i++){
            CheckCapture(folders[i]);var obj=new GameObject("Piece "+i);obj.transform.position=new Vector3(0,0,i==0?2:-2);
            obj.transform.rotation=Quaternion.Euler(0,i==0?0:180,0);
            if(Comparison){var pose=HeadsetPlayback.ComparisonPlacement(camera.transform.position,Vector3.forward,0,2.5f,1.5f,i==1);obj.transform.SetPositionAndRotation(pose.position,pose.rotation);}
            players[i]=obj.AddComponent<VolumetricPlayer>();players[i].ViewCamera=camera;players[i].PlayOnAwake=false;
            players[i].EnableCoarseCulling=true;
            players[i].ActiveBudget=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(folders[i]+"/manifest.json")).active_budget;
            players[i].Load(File.ReadAllBytes(folders[i]+"/model.bytes"));players[i].Seek(.563f);
        }
        controller.Player=players[0];controller.OppositePlayer=players[1];
        controller.SideBySideComparison=Comparison;
        Check(players.All(p=>p.LargestDataBufferBytes<=134217728),"both real captures fit measured Pico per-binding limit without pruning");
        var rt=new RenderTexture(512,512,24,RenderTextureFormat.ARGB32);camera.targetTexture=rt;
        for(int i=0;i<2;i++){
            camera.transform.rotation=Quaternion.Euler(0,Comparison?0:i==0?0:180,0);Render(camera,rt,true);
            foreach(var p in players)p.ReadOrderForTest();
            Check(players[i].ActiveCount>0&&!players[i].Overflowed,"visible piece fits configured active budget "+i);
            if(Comparison)Check(players[1-i].ActiveCount>0&&!players[1-i].Overflowed,"both comparison performers visible together "+i);
            else{
                Check(players[1-i].ActiveCount==0,"opposite piece culled behind viewer "+i);
                Check(players[1-i].SkippedOutsideView&&players[1-i].LastPreparationDispatches==0,"real opposite performer skips sorting "+i);
            }
            RenderTexture.active=rt;var tex=new Texture2D(512,512,TextureFormat.RGBA32,false);tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();
            Check(tex.GetPixels32().Count(c=>c.a>20)>500,"two-piece actual raster "+i);
            Check(tex.GetPixels32()[0].a==0,"two-piece passthrough remains transparent "+i);
            File.WriteAllBytes("Builds/dual-piece-"+i+".png",tex.EncodeToPNG());UnityEngine.Object.DestroyImmediate(tex);
        }
        controller.SeekBy(-999);Check(players.All(p=>p.TimeSeconds==0&&!p.IsPlaying),"paired scrub clamps both clips");
        controller.SetBudget(131072);Check(players.All(p=>p.ActiveBudget==131072),"paired budget control");
        controller.SetBudget(65536);controller.SetPlaying(true);Check(players.All(p=>p.IsPlaying),"paired resume");
        if(Comparison)Check(Mathf.Abs(players[0].TimeSeconds-players[1].TimeSeconds)<.0001f,"comparison resumes at matched timestamps");
        controller.MinimumActiveBudget=65536;controller.OppositeMinimumActiveBudget=131072;controller.SetBudget(32768);
        Check(players[0].ActiveBudget==65536&&players[1].ActiveBudget==131072,"budget controls cannot undercut verified per-piece minimum");
        players[0].Unload();Check(controller.HasLoadedCapture,"one failed capture cannot hide the other loaded piece");
        players[1].Unload();Check(!controller.HasLoadedCapture&&!VolumetricPlayer.Loaded.Any(),"both GPU allocations released");
        camera.targetTexture=null;RenderTexture.active=null;rt.Release();UnityEngine.Object.DestroyImmediate(rt);
        File.WriteAllText("Builds/dual-render-check.txt","PASS: two real captures, opposed inward placement, front/back frustum culling, transparent alpha, paired seek/budget/play, cleanup.\n");
    }
    public static void BuildAndroid()
    {
        bool candidate=Environment.GetEnvironmentVariable("V4D_CANDIDATE_BUILD")=="1";
        Check(!Comparison||(candidate&&ExplicitPair),"SHARP comparison requires an explicit Lab pair");
        Check(!DualCapture||candidate,"dual scene is Lab-only");
        CompileCheck();
        var identity=CheckCapture();
        var captureManifest=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(CaptureFolder+"/manifest.json"));
        Directory.CreateDirectory("Assets/Generated");
        var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var data=ScriptableObject.CreateInstance<UniversalRendererData>();AssetDatabase.CreateAsset(data,"Assets/Generated/Renderer.asset");
        var fidelity=ScriptableObject.CreateInstance<FidelityRendererFeature>();fidelity.name="Fidelity source-color composite";
        data.rendererFeatures.Add(fidelity);AssetDatabase.AddObjectToAsset(fidelity,data);
        var pipeline=UniversalRenderPipelineAsset.Create(data);pipeline.msaaSampleCount=1;pipeline.supportsHDR=false;
        AssetDatabase.CreateAsset(pipeline,"Assets/Generated/URP.asset");GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
        var rig=new GameObject("XR Origin");var manager=rig.AddComponent<PXR_Manager>();manager.usePremultipliedAlpha=true;
        var offset=new GameObject("Floor offset");offset.transform.SetParent(rig.transform,false);
        var camera=new GameObject("Head").AddComponent<Camera>();camera.tag="MainCamera";camera.transform.SetParent(offset.transform,false);
        var origin=rig.AddComponent<XROrigin>();origin.Camera=camera;origin.CameraFloorOffsetObject=offset;
        origin.RequestedTrackingOriginMode=XROrigin.TrackingOriginMode.Floor;
        camera.nearClipPlane=.05f;camera.farClipPlane=30;camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=Color.clear;camera.allowHDR=false;
        camera.GetUniversalAdditionalCameraData().renderPostProcessing=false;
        camera.gameObject.AddComponent<HeadsetPlayback>();
        var volume=new GameObject("Capture");volume.transform.position=new Vector3(0,0,2.5f);
        var player=volume.AddComponent<VolumetricPlayer>();player.Model=AssetDatabase.LoadAssetAtPath<TextAsset>(CaptureFolder+"/model.bytes");player.ViewCamera=camera;
        player.PlayOnAwake=false;player.EnableCoarseCulling=DualCapture||SingleCapture;
        player.ActiveBudget=captureManifest.active_budget>0?captureManifest.active_budget:65536;player.RenderingEnabled=false;
        Check(player.Model!=null,"capture imported as binary TextAsset");
        var playback=camera.GetComponent<HeadsetPlayback>();playback.Player=player;playback.Rig=origin;playback.CaptureId=identity.id;playback.CaptureName=identity.name;
        playback.SideBySideComparison=Comparison;
        if(Comparison)playback.PlacementDistance=2.5f;
        playback.QualityRevision=captureManifest.quality_revision;playback.GeometryProvider=captureManifest.geometry_provider;
        if(SingleCapture)playback.MinimumActiveBudget=player.ActiveBudget;
        playback.RendererBuildId="r5-"+DateTime.UtcNow.ToString("yyyyMMdd-HHmmss");
        if(DualCapture){
            var oppositeIdentity=CheckCapture(OppositeFolder);
            var oppositeManifest=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(OppositeFolder+"/manifest.json"));
            var other=new GameObject("Opposite capture");other.transform.SetPositionAndRotation(new Vector3(0,0,-2),Quaternion.Euler(0,180,0));
            var second=other.AddComponent<VolumetricPlayer>();second.Model=AssetDatabase.LoadAssetAtPath<TextAsset>(OppositeFolder+"/model.bytes");
            second.ViewCamera=camera;second.PlayOnAwake=false;second.RenderingEnabled=false;second.ActiveBudget=oppositeManifest.active_budget;second.EnableCoarseCulling=true;
            Check(second.Model!=null,"opposite capture imported as binary TextAsset");
            playback.OppositePlayer=second;playback.OppositeCaptureId=oppositeIdentity.id;playback.OppositeCaptureName=oppositeIdentity.name;
            playback.MinimumActiveBudget=player.ActiveBudget;playback.OppositeMinimumActiveBudget=second.ActiveBudget;
            Check(!other.transform.IsChildOf(rig.transform),"opposite capture world locked outside XR rig");
        }
        if(SingleCapture&&!DualCapture)Check(UnityEngine.Object.FindObjectsByType<VolumetricPlayer>(FindObjectsSortMode.None).Length==1&&playback.OppositePlayer==null,"single-capture scene contains only the requested performer");
        if(ExplicitPair)Check(UnityEngine.Object.FindObjectsByType<VolumetricPlayer>(FindObjectsSortMode.None).Length==2&&playback.OppositePlayer!=null,"explicit pair contains exactly two performers");
        Check(!volume.transform.IsChildOf(rig.transform),"MR volume outside tracking rig");
        var artFolder=Environment.GetEnvironmentVariable("V4D_ART_CAPTURE_FOLDER");
        if(!string.IsNullOrEmpty(artFolder)){
            Check(candidate&&DualCapture&&!Comparison,"art addition is dual Lab only");
            Check(artFolder=="Assets/SingleCaptures/a3c064306183","art path scoped");
            var artIdentity=CheckCapture(artFolder);
            var artManifest=JsonUtility.FromJson<CaptureManifest>(File.ReadAllText(artFolder+"/manifest.json"));
            var artObject=new GameObject("Three-angle ART composite (uncalibrated)");
            var art=artObject.AddComponent<VolumetricPlayer>();art.Model=AssetDatabase.LoadAssetAtPath<TextAsset>(artFolder+"/model.bytes");
            art.ViewCamera=camera;art.PlayOnAwake=false;art.RenderingEnabled=false;art.EnableCoarseCulling=true;art.ActiveBudget=artManifest.active_budget;
            playback.ArtPlayer=art;
            Check(art.Model!=null&&UnityEngine.Object.FindObjectsByType<VolumetricPlayer>(FindObjectsSortMode.None).Length==3,"three distinct pieces included");
        }
        Check(camera.backgroundColor.a==0&&manager.usePremultipliedAlpha,"transparent premultiplied MR eye layer");
        Check(origin.RequestedTrackingOriginMode==XROrigin.TrackingOriginMode.Floor,"floor-relative XR origin");
        EditorSceneManager.SaveScene(scene,"Assets/Generated/Capture.unity");
        PlayerSettings.companyName="KrispXR";PlayerSettings.productName=candidate?"Volumetric4D Fidelity Lab":"Volumetric4D Pico Preview";
        PlayerSettings.bundleVersion=candidate?(ExplicitPair?"1.4.1":SingleCapture?"1.4.0":DualCapture?"1.3.3":"1.2.1"):"1.2.0";PlayerSettings.Android.bundleVersionCode=candidate?(ExplicitPair?10:SingleCapture?9:DualCapture?8:4):3;
        PlayerSettings.enableFrameTimingStats=true;
        if(!string.IsNullOrEmpty(artFolder)){PlayerSettings.bundleVersion="1.5.0";PlayerSettings.Android.bundleVersionCode=11;}
        PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android,candidate?"art.krisp.volumetric4d.candidate":"art.krisp.volumetric4d.preview");
        if(Comparison){
            PlayerSettings.productName="Fidelity Lab - SHARP A-B";PlayerSettings.bundleVersion="1.0.0";PlayerSettings.Android.bundleVersionCode=1;
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android,"art.krisp.volumetric4d.sharplab");
        }
        PlayerSettings.SetScriptingBackend(NamedBuildTarget.Android,ScriptingImplementation.IL2CPP);
        PlayerSettings.Android.targetArchitectures=AndroidArchitecture.ARM64;PlayerSettings.Android.applicationEntry=AndroidApplicationEntry.Activity;
        PlayerSettings.Android.minSdkVersion=AndroidSdkVersions.AndroidApiLevel29;PlayerSettings.Android.targetSdkVersion=AndroidSdkVersions.AndroidApiLevelAuto;
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android,false);PlayerSettings.SetGraphicsAPIs(BuildTarget.Android,new[]{GraphicsDeviceType.Vulkan});
        PlayerSettings.colorSpace=ColorSpace.Linear;PlayerSettings.SetManagedStrippingLevel(NamedBuildTarget.Android,ManagedStrippingLevel.Low);
        PlayerSettings.SetApiCompatibilityLevel(NamedBuildTarget.Android,ApiCompatibilityLevel.NET_Standard);
        var per=ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();AssetDatabase.CreateAsset(per,"Assets/Generated/XRSettings.asset");
        EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey,per,true);per.CreateDefaultSettingsForBuildTarget(BuildTargetGroup.Android);
        per.CreateDefaultManagerSettingsForBuildTarget(BuildTargetGroup.Android);var general=per.SettingsForBuildTarget(BuildTargetGroup.Android);general.InitManagerOnStart=true;
        Check(XRPackageMetadataStore.AssignLoader(general.AssignedSettings,"Unity.XR.PXR.PXR_Loader",BuildTargetGroup.Android),"PICO loader");
        var settings=ScriptableObject.CreateInstance<PXR_Settings>();settings.stereoRenderingModeAndroid=PXR_Settings.StereoRenderingModeAndroid.Multiview;
        settings.systemDisplayFrequency=PXR_Settings.SystemDisplayFrequency.RefreshRate72;AssetDatabase.CreateAsset(settings,"Assets/Generated/PicoSettings.asset");
        EditorBuildSettings.AddConfigObject("Unity.XR.PXR.Settings",settings,true);
        var pico=PXR_ProjectSetting.GetProjectConfig();pico.isDataCollectionDisabled=true;pico.videoSeeThrough=true;pico.stageMode=true;
        EditorUtility.SetDirty(pico);AssetDatabase.SaveAssets();
        string apkPath=Environment.GetEnvironmentVariable("V4D_APK_OUTPUT")??"Builds/Volumetric4DPico.apk";
        string exportPath=Environment.GetEnvironmentVariable("V4D_ANDROID_EXPORT");
        bool exportProject=!string.IsNullOrEmpty(exportPath);
        Check(!exportProject||(candidate&&(DualCapture||SingleCapture)),"split build restricted to explicitly staged Lab captures");
        EditorUserBuildSettings.exportAsGoogleAndroidProject=exportProject;
        string outputPath=exportProject?exportPath:apkPath;
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath));
        var result=BuildPipeline.BuildPlayer(new BuildPlayerOptions{scenes=new[]{"Assets/Generated/Capture.unity"},locationPathName=outputPath,target=BuildTarget.Android,options=BuildOptions.None});
        Check(result.summary.result==BuildResult.Succeeded,"Android ARM64 Vulkan build: "+result.summary.totalErrors);
        File.WriteAllText("Builds/android-build.txt",exportProject?"PASS: Android project exported to "+outputPath+"; APK packaging pending.\n":"PASS: APK "+apkPath+" "+new FileInfo(apkPath).Length+" bytes; headset performance/visuals NOT yet tested.\n");
    }
}
