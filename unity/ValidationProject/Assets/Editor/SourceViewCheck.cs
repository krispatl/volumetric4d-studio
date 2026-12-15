using System;
using System.IO;
using System.Linq;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using KrispXR.Volumetric4D;

public static class SourceViewCheck
{
    [Serializable] sealed class Frame {public int frame,width,height;public float time,fx,fy,cx,cy;public float[] view;}
    [Serializable] sealed class Inputs {public string model,camera_model;public float floor;public Frame[] frames;}
    public static void Run()
    {
        string folder=Environment.GetEnvironmentVariable("V4D_IMAGE_GATE")??throw new Exception("Set V4D_IMAGE_GATE");
        var input=JsonUtility.FromJson<Inputs>(File.ReadAllText(Path.Combine(folder,"cameras.json")));
        string results=Path.Combine(folder,"render-"+DateTime.UtcNow.ToString("yyyyMMdd-HHmmss"));Directory.CreateDirectory(results);
        Debug.Log("V4D_SOURCE_OUTPUT "+results);
        var model=File.ReadAllBytes(input.model);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        GraphicsSettings.defaultRenderPipeline=null;QualitySettings.renderPipeline=null;
        var camera=new GameObject("Matched source camera").AddComponent<Camera>();camera.tag="MainCamera";
        camera.orthographic=input.camera_model!="pinhole";camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=Color.clear;
        camera.nearClipPlane=.001f;camera.farClipPlane=100;
        var obj=new GameObject("Unpruned master");obj.transform.position=Vector3.up*input.floor;
        var player=obj.AddComponent<VolumetricPlayer>();player.ViewCamera=camera;player.PlayOnAwake=false;
        player.EnableCoarseCulling=Environment.GetEnvironmentVariable("V4D_COARSE_VISIBILITY")=="1";
        bool raw=Environment.GetEnvironmentVariable("V4D_SOURCE_DISPLAY_DOMAIN")=="1";
        if(!raw)File.WriteAllText(Path.Combine(results,"readback.json"),"{\"rgb\":\"srgb_of_linear_premultiplied\",\"alpha\":\"foreground_coverage\"}");
        player.DisplayDomain=raw;
        if(!raw){
            var renderer=ScriptableObject.CreateInstance<UniversalRendererData>();
            renderer.rendererFeatures.Add(ScriptableObject.CreateInstance<FidelityRendererFeature>());
            var pipeline=UniversalRenderPipelineAsset.Create(renderer);pipeline.msaaSampleCount=1;pipeline.supportsHDR=false;
            GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
            camera.GetUniversalAdditionalCameraData().renderPostProcessing=false;
        }
        Debug.Log("V4D_SOURCE_DISPLAY_DOMAIN "+raw);
        bool quick=Environment.GetEnvironmentVariable("V4D_GATE_QUICK")=="1";
        foreach(int budget in quick?new[]{65536}:new[]{32768,65536,131072}){
            player.ActiveBudget=budget;player.Load(model);
            foreach(var f in quick?input.frames.Take(1):input.frames){
                var v=new Matrix4x4();for(int r=0;r<4;r++)for(int c=0;c<4;c++)v[r,c]=f.view[r*4+c];
                camera.transform.position=v.inverse.GetColumn(3); // Also supplies the correct SH camera position.
                camera.worldToCameraMatrix=v;camera.orthographicSize=f.height/(2*f.fy);camera.aspect=(float)f.width/f.height;
                var p=Matrix4x4.Ortho(-f.width/(2*f.fx),f.width/(2*f.fx),-f.height/(2*f.fy),f.height/(2*f.fy),.001f,100);
                p.m03=2*f.cx/f.width-1;p.m13=1-2*f.cy/f.height;
                if(!camera.orthographic){
                    p=Matrix4x4.Frustum(-f.cx*.001f/f.fx,(f.width-f.cx)*.001f/f.fx,
                        -(f.height-f.cy)*.001f/f.fy,f.cy*.001f/f.fy,.001f,100);
                }
                camera.projectionMatrix=p;
                var rt=new RenderTexture(f.width,f.height,24,RenderTextureFormat.ARGB32,raw?RenderTextureReadWrite.Linear:RenderTextureReadWrite.Default);camera.targetTexture=rt;
                player.Seek(f.time);
                if(raw)camera.Render();else RenderPipeline.SubmitRenderRequest(camera,new UniversalRenderPipeline.SingleCameraRequest{destination=rt});
                player.ReadOrderForTest();
                // An undersized profile is a failed profile, not a reason to
                // skip testing the larger budgets. The renderer fails closed
                // to black; the matched-image score rejects those pixels.
                if(player.Overflowed)Debug.LogWarning($"V4D_PROFILE_OVERFLOW {budget}: frame {f.frame}, {player.ActiveCount}");
                RenderTexture.active=rt;var texture=new Texture2D(f.width,f.height,TextureFormat.RGBA32,false);
                texture.ReadPixels(new Rect(0,0,f.width,f.height),0,0);texture.Apply();
                File.WriteAllBytes(Path.Combine(results,$"unity-{budget}-{f.frame}.png"),texture.EncodeToPNG());
                Debug.Log($"V4D_SOURCE_RENDER frame={f.frame} budget={budget} stored={player.PointCount} active={player.ActiveCount}");
                camera.targetTexture=null;RenderTexture.active=null;rt.Release();UnityEngine.Object.DestroyImmediate(rt);UnityEngine.Object.DestroyImmediate(texture);
            }
        }
        player.Unload();Debug.Log("V4D_SOURCE_RENDER complete; score PNGs before claiming the 1 dB gate");
    }
}
