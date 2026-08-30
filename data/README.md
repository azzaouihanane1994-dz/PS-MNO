# Datasets

This folder contains the HDF5 datasets used by the included experiment configurations.

| File | Description |
| --- | --- |
| `quick_ns32.h5` | Small NS32 dataset for checking the training pipeline. |
| `forced_ns32_core.h5` | Compact forced-NS32 split used for the core comparison and ablations. |
| `forced_ns32_large.h5` | Larger forced-NS32 Reynolds-extrapolation split. |
| `public_ns64.h5` | Public FNO-format two-dimensional Navier-Stokes vorticity split. |
| `jhtdb_plane64_dt40.h5` | Public-token JHTDB `isotropic1024coarse` plane cutout. |

Large HDF5 files are intended to be stored through Git LFS.
