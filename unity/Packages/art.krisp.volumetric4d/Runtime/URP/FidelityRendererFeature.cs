using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace KrispXR.Volumetric4D
{
    /// <summary>Accumulate captured display RGB before a single linear, premultiplied MR composite.</summary>
    public sealed class FidelityRendererFeature : ScriptableRendererFeature
    {
        Material composite;
        FidelityPass pass;
        public override void Create()
        {
            CoreUtils.Destroy(composite);
            composite=CoreUtils.CreateEngineMaterial(Shader.Find("KrispXR/FidelityComposite"));
            pass=new FidelityPass(composite){renderPassEvent=RenderPassEvent.BeforeRenderingTransparents};
        }
        public override void AddRenderPasses(ScriptableRenderer renderer,ref RenderingData data)
        {
            if(composite!=null)renderer.EnqueuePass(pass);
        }
        protected override void Dispose(bool disposing)=>CoreUtils.Destroy(composite);
        sealed class FidelityPass : ScriptableRenderPass
        {
            readonly Material composite;
            public FidelityPass(Material material){composite=material;}
            sealed class DrawData {public List<VolumetricPlayer> players;}
            sealed class CompositeData {public TextureHandle source;public Material material;}
            public override void RecordRenderGraph(RenderGraph graph,ContextContainer frame)
            {
                var camera=frame.Get<UniversalCameraData>().camera;
                var players=new List<VolumetricPlayer>();
                foreach(var player in VolumetricPlayer.Loaded)if(player.RendersCamera(camera)){
                    player.DisplayDomain=true;player.PrepareFrame(camera);players.Add(player);
                }
                if(players.Count==0)return;
                // Opposite, non-intersecting volumes composite far-to-near if
                // the viewer walks outside their midpoint. Intra-volume splats
                // still use independent per-eye sorting; this is not a claim of
                // per-pixel ordering for intersecting transparent volumes.
                var view=camera.worldToCameraMatrix;
                players.Sort((a,b)=>view.MultiplyPoint(a.transform.position).z.CompareTo(view.MultiplyPoint(b.transform.position).z));
                var resources=frame.Get<UniversalResourceData>();
                var desc=graph.GetTextureDesc(resources.activeColorTexture);
                desc.name="Fidelity display-RGB accumulation";desc.colorFormat=GraphicsFormat.R16G16B16A16_SFloat;
                desc.clearBuffer=true;desc.clearColor=Color.clear;desc.depthBufferBits=DepthBits.None;
                var accumulation=graph.CreateTexture(desc);
                using(var builder=graph.AddRasterRenderPass<DrawData>("Fidelity active stereo splats",out var data)){
                    data.players=players;
                    builder.SetRenderAttachment(accumulation,0);
                    builder.SetRenderAttachmentDepth(resources.activeDepthTexture,AccessFlags.Read);
                    builder.SetRenderFunc(static (DrawData d,RasterGraphContext ctx)=>{
                        foreach(var player in d.players)
                            ctx.cmd.DrawMeshInstancedIndirect(player.DrawMesh,0,player.DrawMaterial,0,player.DrawArguments);
                    });
                }
                using(var builder=graph.AddRasterRenderPass<CompositeData>("Fidelity linear MR composite",out var data)){
                    data.source=accumulation;data.material=composite;
                    builder.UseTexture(accumulation,AccessFlags.Read);
                    builder.SetRenderAttachment(resources.activeColorTexture,0,AccessFlags.ReadWrite);
                    builder.SetRenderFunc(static (CompositeData d,RasterGraphContext ctx)=>
                        Blitter.BlitTexture(ctx.cmd,d.source,new Vector4(1,1,0,0),d.material,0));
                }
            }
        }
    }
}
