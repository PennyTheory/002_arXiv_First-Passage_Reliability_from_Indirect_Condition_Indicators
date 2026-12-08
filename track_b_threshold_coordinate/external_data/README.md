# SNL input archives (not redistributed)

Place the three public Sandia National Laboratories (SNL) 18650 cycling archives
here, from the Battery Archive (https://www.batteryarchive.org):

| Logical ID | File name | SHA-256 |
|:--|:--|:--|
| SNL_NMC | `SNL NMC.zip` | `d84fd3940eb802a19ae2c28902263e8dc5d4d320b034d1406206e8ba56664137` |
| SNL_NCA | `SNL NCA.zip` | `39a4cad9b283e94a1b50283f01364ee168b38e1108c72b75b3ca209697890cee` |
| SNL_LFP | `SNL LFP.zip` | `006a335cbcdabc858a85ab0cdbc59a7001150751cf22abe8a7132c85ef63223d` |

The loader refuses to run if a checksum differs. Paths in
`../03_data_governance/LOCAL_INPUTS.json` are relative to the
`track_b_threshold_coordinate/` directory, so run commands from there (or edit
the manifest to point at your copies).
