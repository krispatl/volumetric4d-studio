Shader "KrispXR/FidelityComposite" {
 SubShader {
  Tags { "RenderPipeline"="UniversalPipeline" }
  Pass {
   Cull Off ZWrite Off ZTest Always Blend One OneMinusSrcAlpha
   HLSLPROGRAM
   #pragma vertex Vert
   #pragma fragment Frag
   #pragma multi_compile _ STEREO_INSTANCING_ON STEREO_MULTIVIEW_ON
   #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
   #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"
   float4 Frag(Varyings input):SV_Target {
    UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
    float4 accumulated=SAMPLE_TEXTURE2D_X(_BlitTexture,sampler_PointClamp,input.texcoord);
    float alpha=saturate(accumulated.a);
    // Decode straight foreground once, then premultiply in linear space for
    // correct passthrough. Never decode each Gaussian before source-RGB blending.
    float3 straight=accumulated.rgb/max(alpha,1e-6);
    #ifndef UNITY_COLORSPACE_GAMMA
    straight=SRGBToLinear(straight);
    #endif
    return float4(straight*alpha,alpha);
   }
   ENDHLSL
  }
 }
}
