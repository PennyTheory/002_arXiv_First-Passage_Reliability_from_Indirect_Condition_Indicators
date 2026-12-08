# Raw third-party data (not redistributed)

All raw data remain subject to the providers' licences. Place them under this
directory (or point `DRIFT_DATA_ROOT` at another directory with the same layout).
Simulated reaction-diffusion fields used by several stages are generated in code.

```text
external_data/
  phm2010/                       PHM Society 2010 milling challenge (override: PHM2010_ROOT)
    c1/c1_wear.csv, c1/c1/c_1_001.csv ...   (same for c4, c6)
  06_FEMTOBearingDataSet/        FEMTO / PRONOSTIA (IEEE PHM 2012)
    Training_set/Learning_set/
    Validation_Set/Full_Test_Set/
  07_XJTU-SY_Bearing_Datasets/Data/XJTU-SY_Bearing_Datasets/
  03_diffusion_reaction/2D_diff-react_NA_NA.h5      PDEBench 2-D diffusion-reaction
  HAIRLAB/*.pkl                  HAIRLAB battery cohort (override: DRIFT_HAIRLAB_ROOT)
  16_MIT_Severson/batchdata_updated_struct_errorcorrect/
    2017-05-12_..., 2017-06-30_..., 2018-04-12_batchdata_updated_struct_errorcorrect.mat
                                 (override: DRIFT_MIT_ROOT)
  15_NASA_PCoE/**/data/Matlab/RW*.mat              NASA PCoE randomized battery usage
  14_NASA/02_Battery_Data_Set/*/B*.mat             NASA Ames classic battery data
```

The NASA loaders verify raw-file SHA-256 values against the locked manifests in
`../protocols/` and refuse to run on different files.
