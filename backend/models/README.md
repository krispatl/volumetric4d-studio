# Licensed body-model assets

The `smplx` Python dependency supplies loader code only. It does **not** include
the SMPL-X body-model parameters.

1. Register at <https://smpl-x.is.tue.mpg.de>.
2. Read and accept the license that applies to your use. The public software
   license is for non-commercial scientific research; commercial use requires
   separate licensing.
3. Download the SMPL-X model archive.
4. Place at least the neutral NPZ file here:

   ```text
   backend/models/
   └── smplx/
       └── SMPLX_NEUTRAL.npz
   ```

Optional gender-specific files are `SMPLX_FEMALE.npz` and `SMPLX_MALE.npz`.
The flat official filename `backend/models/SMPLX_NEUTRAL_2020.npz` is also
recognized, so extracting that archive does not require renaming the asset.
The `.gitignore` excludes all `.npz` and `.pkl` files under this directory so
licensed assets cannot be committed accidentally.

Set `SMPLX_MODEL_ROOT` to another directory containing the same `smplx/`
subdirectory when you prefer to keep the assets elsewhere.
