using System;
using System.IO;
using UnityEngine;

namespace KrispXR.Volumetric4D
{
    public sealed class NativeClip
    {
        public readonly float[] Rows;
        public readonly int Count;
        public readonly float Fps, Duration;
        public const int Stride = 28;
        public const int MaximumStoredPoints = 1200000;
        public NativeClip(byte[] bytes, int maxPoints = MaximumStoredPoints)
        {
            if (bytes == null || bytes.Length < 32) throw new InvalidDataException("Truncated 4DGS header");
            using var reader = new BinaryReader(new MemoryStream(bytes, false));
            if (System.Text.Encoding.ASCII.GetString(reader.ReadBytes(8)) != "V4DGS001" || reader.ReadUInt32() != 1)
                throw new InvalidDataException("Unsupported 4DGS format; use a native Studio export");
            uint count = reader.ReadUInt32(), degree = reader.ReadUInt32(), stride = reader.ReadUInt32();
            Fps = reader.ReadSingle(); Duration = reader.ReadSingle();
            if (count < 1 || count > maxPoints || degree != 1 || stride != Stride ||
                !Finite(Fps) || Fps <= 0 || Fps > 240 || !Finite(Duration) || Duration <= 0 ||
                bytes.LongLength != 32L + count * Stride * 4L)
                throw new InvalidDataException("Invalid header or mobile budget exceeded; export a Pico profile");
            Count = (int)count; Rows = new float[Count * Stride];
            for (int i = 0; i < Rows.Length; i++)
            {
                Rows[i] = reader.ReadSingle();
                if (!Finite(Rows[i])) throw new InvalidDataException("Non-finite primitive");
            }
            for (int i = 0; i < Count; i++)
            {
                int b = i * Stride; float q = 0;
                for (int j = 6; j < 10; j++) q += Rows[b+j]*Rows[b+j];
                if (Mathf.Abs(q-1) > .003f || Rows[b+10] <= 0 || Rows[b+11] <= 0 || Rows[b+12] <= 0 ||
                    Rows[b+27] <= 0 || Rows[b+25] < 0 || Rows[b+25] > 1)
                    throw new InvalidDataException("Invalid rotation, scale or opacity");
                for(int j=0;j<6;j++)if(Mathf.Abs(Rows[b+j])>10000)throw new InvalidDataException("Unbounded geometry");
                for(int j=10;j<13;j++)if(Rows[b+j]>100)throw new InvalidDataException("Unbounded covariance");
                for(int j=13;j<25;j++)if(Mathf.Abs(Rows[b+j])>64)throw new InvalidDataException("Unbounded color");
                if(Mathf.Abs(Rows[b+26])>3600 || Rows[b+27]>3600)throw new InvalidDataException("Unbounded temporal support");
            }
        }
        static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
        public Vector3 Position(int i, float time)
        {
            int b=i*Stride; float dt=time-Rows[b+26];
            return new Vector3(Rows[b]+Rows[b+3]*dt,Rows[b+1]+Rows[b+4]*dt,-Rows[b+2]-Rows[b+5]*dt);
        }
        public float Opacity(int i, float time)
        {
            int b=i*Stride; float dt=(time-Rows[b+26])/Rows[b+27];
            return Rows[b+25]*Mathf.Exp(-.5f*dt*dt);
        }
    }
}
