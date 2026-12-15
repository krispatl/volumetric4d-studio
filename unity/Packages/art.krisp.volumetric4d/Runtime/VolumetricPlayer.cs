using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR;
using Unity.Profiling;

namespace KrispXR.Volumetric4D
{
    [DisallowMultipleComponent]
    public sealed class VolumetricPlayer : MonoBehaviour
    {
        static readonly HashSet<VolumetricPlayer> loaded=new();
        public static IEnumerable<VolumetricPlayer> Loaded=>loaded;
        public Mesh DrawMesh=>mesh;
        public Material DrawMaterial=>material;
        public ComputeBuffer DrawArguments=>args;
        public bool RendersCamera(Camera camera)=>RenderingEnabled&&clip!=null&&camera==(ViewCamera!=null?ViewCamera:Camera.main);
        public TextAsset Model;
        public bool PlayOnAwake=true,Loop=true,RenderingEnabled=true;
        [Range(.1f,4)] public float Exposure=1;
        [Range(.1f,2)] public float Speed=1;
        public int ActiveBudget=65536;
        public Camera ViewCamera;
        // Used by the source-domain accumulation pass, not by direct eye draws.
        public bool DisplayDomain;
        public float TimeSeconds {get;private set;}
        public bool IsPlaying {get;private set;}
        public string LastError {get;private set;}
        public int PointCount=>clip?.Count??0;
        public int ActiveCount {get;private set;}
        public int CandidateCount {get;private set;}
        public float Duration=>clip?.Duration??0;
        public bool Overflowed {get;private set;}
        public float LastPreparationMs {get;private set;}
        public int SortCapacity=>capacity;
        public int TemporalUploadCount {get;private set;}
        // Opt-in Lab optimization. Legacy Preview behavior stays unchanged.
        public bool EnableCoarseCulling;
        public bool SkippedOutsideView {get;private set;}
        public int LastPreparationDispatches {get;private set;}
        public int CoarseSkippedFrames {get;private set;}
        static readonly uint[] emptyArguments={6,0,0,0,0},emptyCounters={0,0,0,0};
        static readonly ProfilerMarker prepareMarker=new("Fidelity.PrepareStereo");
        NativeClip clip;
        TemporalIndex temporal;
        ComputeBuffer data,dataTail,candidates,order,keys,scratchOrder,scratchKeys,counters,args,dispatch;
        ComputeBuffer finalOrder;
        ComputeShader sorter;
        Material material;
        Mesh mesh;
        int capacity,lastBin=-1,generation;
        int clearKernel,cullKernel,argsKernel,initKernel,sortKernel,mergeKernel,reverseKernel;
        float nextReadback;
        bool readbackPending;
        public static int FirstBufferRows(int count,long maximumBytes) {
            if(count<1||count>NativeClip.MaximumStoredPoints)throw new ArgumentOutOfRangeException(nameof(count));
            int rows=(count+1)/2;
            if((long)rows*NativeClip.Stride*sizeof(float)>maximumBytes)
                throw new NotSupportedException("Capture partition exceeds the device GPU buffer limit");
            return rows;
        }
        public long LargestDataBufferBytes=>data==null?0:Math.Max((long)data.count*data.stride,(long)dataTail.count*dataTail.stride);

        void OnEnable(){if(Model!=null){try{Load(Model.bytes);}catch(Exception e){LastError=e.Message;Release();Debug.LogError(e.Message,this);}}}
        public void Load(byte[] bytes)
        {
            Release();LastError=null;Overflowed=false;
            if(!SystemInfo.supportsComputeShaders)throw new NotSupportedException("Compute shaders required; use Vulkan on PICO");
            if(ActiveBudget!=32768&&ActiveBudget!=65536&&ActiveBudget!=131072&&ActiveBudget!=262144)throw new ArgumentException("Choose a 32K, 64K, 128K or experimental 256K active budget");
            clip=new NativeClip(bytes);temporal=new TemporalIndex(clip);
            // The allocation ceiling is independent of the selectable active
            // budget, so on-headset A/B tests don't reload a 1.2M-row master.
            capacity=Mathf.NextPowerOfTwo(Mathf.Clamp(temporal.MaxCandidates,1,Math.Max(131072,ActiveBudget)));
            var shader=Shader.Find("KrispXR/Native4DGaussian");
            if(shader==null||!shader.isSupported)throw new NotSupportedException("Gaussian shader unavailable");
            sorter=Instantiate(Resources.Load<ComputeShader>("Volumetric4DSort"));
            if(sorter==null)throw new InvalidOperationException("Missing active sorter");
            int firstVectors=FirstBufferRows(clip.Count,SystemInfo.maxGraphicsBufferSize)*7;
            int tailVectors=clip.Count*7-firstVectors;
            var packed=new Vector4[firstVectors];
            for(int i=0;i<firstVectors;i++)packed[i]=new Vector4(clip.Rows[i*4],clip.Rows[i*4+1],clip.Rows[i*4+2],clip.Rows[i*4+3]);
            data=new ComputeBuffer(firstVectors,16);data.SetData(packed);
            dataTail=new ComputeBuffer(Math.Max(1,tailVectors),16);
            for(int i=0;i<tailVectors;i++){int at=(firstVectors+i)*4;packed[i]=new Vector4(clip.Rows[at],clip.Rows[at+1],clip.Rows[at+2],clip.Rows[at+3]);}
            if(tailVectors>0)dataTail.SetData(packed,0,0,tailVectors);
            sorter.SetInt("_DataSplit",firstVectors);
            if((long)Math.Max(1,temporal.CandidateIds.Length)*sizeof(uint)>SystemInfo.maxGraphicsBufferSize)
                throw new NotSupportedException("Temporal index exceeds the device GPU buffer limit");
            candidates=new ComputeBuffer(Math.Max(1,temporal.CandidateIds.Length),4);
            if(temporal.CandidateIds.Length>0)candidates.SetData(temporal.CandidateIds);
            TemporalUploadCount=1;
            order=new ComputeBuffer(capacity*2,4);keys=new ComputeBuffer(capacity*2,4);
            scratchOrder=new ComputeBuffer(capacity*2,4);scratchKeys=new ComputeBuffer(capacity*2,4);
            counters=new ComputeBuffer(4,4);args=new ComputeBuffer(5,4,ComputeBufferType.IndirectArguments);
            dispatch=new ComputeBuffer(3,4,ComputeBufferType.IndirectArguments);
            clearKernel=sorter.FindKernel("Clear");cullKernel=sorter.FindKernel("Cull");argsKernel=sorter.FindKernel("Arguments");
            initKernel=sorter.FindKernel("Init");sortKernel=sorter.FindKernel("LocalSort");mergeKernel=sorter.FindKernel("Merge");
            reverseKernel=sorter.FindKernel("MergeReverse");
            foreach(int kernel in new[]{clearKernel,cullKernel,argsKernel,initKernel,sortKernel,mergeKernel,reverseKernel}){
                sorter.SetBuffer(kernel,"_Data",data);sorter.SetBuffer(kernel,"_DataTail",dataTail);sorter.SetBuffer(kernel,"_Candidates",candidates);
                sorter.SetBuffer(kernel,"_Order",kernel==reverseKernel?scratchOrder:order);sorter.SetBuffer(kernel,"_Keys",kernel==reverseKernel?scratchKeys:keys);
                sorter.SetBuffer(kernel,"_Counters",counters);sorter.SetBuffer(kernel,"_Args",args);sorter.SetBuffer(kernel,"_Dispatch",dispatch);
                sorter.SetBuffer(kernel,"_ScratchOrder",kernel==reverseKernel?order:scratchOrder);sorter.SetBuffer(kernel,"_ScratchKeys",kernel==reverseKernel?keys:scratchKeys);
            }
            bool outputInScratch=false;for(int k=256;k<capacity;k*=2)outputInScratch=!outputInScratch;
            finalOrder=outputInScratch?scratchOrder:order;
            material=new Material(shader){name="Native 4DGS active stereo",enableInstancing=true};
            material.SetBuffer("_Data",data);material.SetBuffer("_DataTail",dataTail);material.SetInt("_DataSplit",firstVectors);
            material.SetBuffer("_Order",finalOrder);material.SetInt("_Capacity",capacity);
            sorter.SetInt("_Count",clip.Count);sorter.SetInt("_Capacity",capacity);
            Debug.Log($"V4D_GPU_PARTITIONS points={clip.Count} largestBytes={LargestDataBufferBytes} deviceLimit={SystemInfo.maxGraphicsBufferSize}",this);
            Debug.Log($"V4D_RESIDENT_INDEX points={clip.Count} ids={temporal.CandidateIds.Length} maxCandidates={temporal.MaxCandidates} sortCapacity={capacity} uploads={TemporalUploadCount}",this);
            mesh=new Mesh{name="One instanced Gaussian quad"};
            mesh.vertices=new[]{new Vector3(-1,-1,0),new Vector3(1,-1,0),new Vector3(-1,1,0),new Vector3(1,1,0)};
            mesh.triangles=new[]{0,1,2,2,1,3};mesh.UploadMeshData(true);
            loaded.Add(this);Camera.onPreCull+=BeforeBuiltinCamera;
            IsPlaying=PlayOnAwake;TimeSeconds=0;PrepareFrame(ViewCamera!=null?ViewCamera:Camera.main);
        }
        void BeforeBuiltinCamera(Camera camera){if(GraphicsSettings.currentRenderPipeline==null)Draw(camera);}
        void Draw(Camera camera){
            if(camera!=(ViewCamera!=null?ViewCamera:Camera.main)||clip==null||!RenderingEnabled)return;
            PrepareFrame(camera);
            Graphics.DrawMeshInstancedIndirect(mesh,0,material,new Bounds(transform.position,Vector3.one*20000),
                args,0,null,ShadowCastingMode.Off,false,gameObject.layer,camera,LightProbeUsage.Off);
        }
        void LateUpdate(){
            if(clip==null||!IsPlaying)return;TimeSeconds+=Time.deltaTime*Speed;
            if(TimeSeconds>Duration){if(Loop)TimeSeconds%=Duration;else{TimeSeconds=Duration;Pause();}}
        }
        public void Play()=>IsPlaying=true;
        public void Pause()=>IsPlaying=false;
        public void SetActiveBudget(int budget){
            if(budget!=32768&&budget!=65536&&budget!=131072&&budget!=262144)throw new ArgumentOutOfRangeException(nameof(budget));
            if(budget>131072&&capacity<262144)throw new InvalidOperationException("Set experimental 256K budget before loading the model");
            ActiveBudget=budget;Overflowed=false;LastError=null;nextReadback=0;
            PrepareFrame(ViewCamera!=null?ViewCamera:Camera.main);
        }
        public void Unload()=>Release();
        public void Seek(float seconds){TimeSeconds=Mathf.Clamp(seconds,0,Duration);PrepareFrame(ViewCamera!=null?ViewCamera:Camera.main);}
        // Optional camera-space overrides support reproducible stereo GPU tests.
        public void PrepareFrame(Camera camera,Matrix4x4? leftViewOverride=null,Matrix4x4? rightViewOverride=null){
            if(clip==null||camera==null)return;
            using var marker=prepareMarker.Auto();
            long started=System.Diagnostics.Stopwatch.GetTimestamp();
            int bin=temporal.Bin(TimeSeconds);
            if(bin!=lastBin){CandidateCount=temporal.Count(bin);sorter.SetInt("_CandidateOffset",temporal.Offset(bin));sorter.SetInt("_CandidateCount",CandidateCount);lastBin=bin;}
            bool stereo=camera.stereoEnabled;
            var left=(stereo?camera.GetStereoViewMatrix(Camera.StereoscopicEye.Left):camera.worldToCameraMatrix)*transform.localToWorldMatrix;
            var right=(stereo?camera.GetStereoViewMatrix(Camera.StereoscopicEye.Right):camera.worldToCameraMatrix)*transform.localToWorldMatrix;
            left=leftViewOverride??left;right=rightViewOverride??right;
            var lp=stereo?camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Left):camera.projectionMatrix;
            var rp=stereo?camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Right):camera.projectionMatrix;
            var scale=transform.lossyScale;float worldScale=Mathf.Max(Mathf.Abs(scale.x),Mathf.Abs(scale.y),Mathf.Abs(scale.z));
            LastPreparationDispatches=0;
            if(EnableCoarseCulling&&(CandidateCount==0||
                (!ConservativeVisibility.MayBeVisible(temporal.CenterBounds(bin),temporal.Radius(bin),worldScale,left,lp,camera.orthographic,camera.nearClipPlane)&&
                 !ConservativeVisibility.MayBeVisible(temporal.CenterBounds(bin),temporal.Radius(bin),worldScale,right,rp,camera.orthographic,camera.nearClipPlane)))){
                if(!SkippedOutsideView){
                    // Invalidate pending diagnostics, and clear stale draw counts
                    // only on the visibility transition, never every hidden frame.
                    generation++;readbackPending=false;args.SetData(emptyArguments);counters.SetData(emptyCounters);
                }
                SkippedOutsideView=true;CoarseSkippedFrames++;ActiveCount=0;Overflowed=false;LastError=null;
                LastPreparationMs=(float)((System.Diagnostics.Stopwatch.GetTimestamp()-started)*1000.0/System.Diagnostics.Stopwatch.Frequency);
                return;
            }
            SkippedOutsideView=false;
            sorter.SetInt("_Budget",ActiveBudget);
            sorter.SetFloat("_Time",TimeSeconds);sorter.SetFloat("_Near",camera.nearClipPlane);
            sorter.SetFloat("_WorldScale",worldScale);
            sorter.SetMatrix("_ViewLeft",left);sorter.SetMatrix("_ViewRight",right);
            sorter.SetVector("_Focal",new Vector4(Mathf.Abs(lp.m00),Mathf.Abs(lp.m11),Mathf.Abs(rp.m00),Mathf.Abs(rp.m11)));
            sorter.SetFloat("_Orthographic",camera.orthographic?1:0);
            sorter.SetVector("_ProjectionOffset",camera.orthographic?new Vector4(lp.m03,lp.m13,rp.m03,rp.m13):new Vector4(lp.m02,lp.m12,rp.m02,rp.m12));
            // PICO multiview uses one instance for both views. SPI uses two.
            int eyeInstances=stereo&&XRSettings.stereoRenderingMode==XRSettings.StereoRenderingMode.SinglePassInstanced?2:1;
            sorter.SetInt("_EyeInstances",eyeInstances);
            sorter.Dispatch(clearKernel,Mathf.Max(1,(capacity*2+255)/256),1,1);
            if(CandidateCount>0)sorter.Dispatch(cullKernel,(CandidateCount+255)/256,1,1);
            sorter.Dispatch(argsKernel,1,1,1);sorter.DispatchIndirect(initKernel,dispatch);
            sorter.DispatchIndirect(sortKernel,dispatch);
            LastPreparationDispatches=4+(CandidateCount>0?1:0);
            // One shared-memory block sort, then stable parallel merge passes.
            // At 64K: 9 sorting dispatches instead of 136 global bitonic passes.
            bool reverse=false;
            for(int k=256;k<capacity;k*=2){
                sorter.SetInt("_K",k);sorter.DispatchIndirect(reverse?reverseKernel:mergeKernel,dispatch);reverse=!reverse;
                LastPreparationDispatches++;
            }
            material.SetFloat("_TimeSeconds",TimeSeconds);material.SetFloat("_Exposure",Exposure);
            material.SetFloat("_DisplayDomain",DisplayDomain?1:0);
            material.SetMatrix("_LocalToWorld",transform.localToWorldMatrix);material.SetMatrix("_WorldToLocal",transform.worldToLocalMatrix);
            if(Application.isPlaying&&!readbackPending&&Time.unscaledTime>=nextReadback&&SystemInfo.supportsAsyncGPUReadback){
                nextReadback=Time.unscaledTime+1;readbackPending=true;int token=generation;
                AsyncGPUReadback.Request(counters,request=>{
                    if(token!=generation)return;readbackPending=false;if(request.hasError)return;
                    var values=request.GetData<uint>();ActiveCount=(int)values[0];Overflowed=ActiveCount>ActiveBudget;
                    LastError=Overflowed?$"Active budget exceeded: {ActiveCount}/{ActiveBudget}. Select a larger verified profile.":null;
                });
            }
            LastPreparationMs=(float)((System.Diagnostics.Stopwatch.GetTimestamp()-started)*1000.0/System.Diagnostics.Stopwatch.Frequency);
        }
        public uint[] ReadOrderForTest(int eye=0){
            if(eye<0||eye>1)throw new ArgumentOutOfRangeException(nameof(eye));
            var counts=new uint[4];counters.GetData(counts);ActiveCount=(int)counts[0];Overflowed=ActiveCount>ActiveBudget;
            int n=(int)counts[1];var result=new uint[n];finalOrder.GetData(result,0,eye*capacity,n);return result;
        }
        public uint[] ReadDrawArgumentsForTest(){var result=new uint[5];args.GetData(result);return result;}
        void OnDisable()=>Release();
        static void DisposeObject(UnityEngine.Object value){if(value!=null){if(Application.isPlaying)Destroy(value);else DestroyImmediate(value);}}
        void Release(){
            loaded.Remove(this);generation++;readbackPending=false;Camera.onPreCull-=BeforeBuiltinCamera;
            foreach(var buffer in new[]{data,dataTail,candidates,order,keys,scratchOrder,scratchKeys,counters,args,dispatch})buffer?.Release();
            data=dataTail=candidates=order=keys=scratchOrder=scratchKeys=counters=args=dispatch=null;
            finalOrder=null;TemporalUploadCount=0;LastPreparationMs=0;
            SkippedOutsideView=false;LastPreparationDispatches=CoarseSkippedFrames=0;
            DisposeObject(mesh);DisposeObject(material);DisposeObject(sorter);mesh=null;material=null;sorter=null;
            clip=null;temporal=null;lastBin=-1;IsPlaying=false;ActiveCount=CandidateCount=0;
        }
    }
}
