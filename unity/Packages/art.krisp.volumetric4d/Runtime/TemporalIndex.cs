using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
namespace KrispXR.Volumetric4D
{
    // Conservative bin membership; includes every instant, not just samples.
    public sealed class TemporalIndex
    {
        public const float AlphaCutoff=1f/255f;
        readonly int[] offsets;
        readonly Bounds[] centers;
        readonly float[] radii;
        // Uploaded once. Playback changes only a range, never the ID buffer.
        public uint[] CandidateIds {get;}
        readonly float rate;
        public int MaxCandidates {get;}
        public TemporalIndex(NativeClip clip)
        {
            rate=Mathf.Min(30,clip.Fps);
            int count=Mathf.CeilToInt(clip.Duration*rate)+1;
            if(count>108001)throw new InvalidDataException("Temporal index exceeds safety bound");
            var lists=new List<uint>[count];
            centers=new Bounds[count];radii=new float[count];
            for(int b=0;b<count;b++)lists[b]=new List<uint>();
            long memberships=0;
            for(int i=0;i<clip.Count;i++)
            {
                int o=i*NativeClip.Stride;float alpha=clip.Rows[o+25];
                if(alpha<AlphaCutoff)continue;
                float support=clip.Rows[o+27]*Mathf.Sqrt(2*Mathf.Log(alpha/AlphaCutoff));
                int first=Mathf.Max(0,Mathf.FloorToInt((clip.Rows[o+26]-support)*rate));
                int last=Mathf.Min(count-1,Mathf.FloorToInt((clip.Rows[o+26]+support)*rate));
                memberships+=Math.Max(0,last-first+1);
                if(memberships>32000000)throw new InvalidDataException("Temporal index exceeds 128 MB; shorten capture");
                for(int b=first;b<=last;b++){
                    // Linear motion extrema over the ENTIRE bin, including seeks
                    // between source frames. Radius matches the GPU's support.
                    Vector3 a=clip.Position(i,b/rate),z=clip.Position(i,Mathf.Min(clip.Duration,(b+1)/rate));
                    if(lists[b].Count==0)centers[b]=new Bounds(a,Vector3.zero);
                    centers[b].Encapsulate(a);centers[b].Encapsulate(z);
                    radii[b]=Mathf.Max(radii[b],3.33f*Mathf.Max(clip.Rows[o+10],Mathf.Max(clip.Rows[o+11],clip.Rows[o+12])));
                    lists[b].Add((uint)i);
                }
            }
            offsets=new int[count+1];CandidateIds=new uint[(int)memberships];
            for(int b=0;b<count;b++){
                offsets[b+1]=offsets[b]+lists[b].Count;
                lists[b].CopyTo(CandidateIds,offsets[b]);
                MaxCandidates=Math.Max(MaxCandidates,lists[b].Count);
            }
        }
        public int Bin(float time)=>Mathf.Clamp(Mathf.FloorToInt(time*rate),0,offsets.Length-2);
        public int Offset(int bin)=>offsets[bin];
        public int Count(int bin)=>offsets[bin+1]-offsets[bin];
        public Bounds CenterBounds(int bin)=>centers[bin];
        public float Radius(int bin)=>radii[bin];
        // Compatibility helper for diagnostics/tests, not the playback path.
        public uint[] At(float time){int b=Bin(time);var result=new uint[Count(b)];Array.Copy(CandidateIds,Offset(b),result,0,result.Length);return result;}
    }
}
