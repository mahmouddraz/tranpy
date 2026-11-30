# Bundled data

| File | Content | Source | Licence |
|---|---|---|---|
| `snapshots/ieee9.npz`, `snapshots/newengland.npz` | Labelled pre-fault snapshots of the IEEE 9-bus and New England (IEEE 39-bus) systems | Simulated with PowerFactory by the TranPy authors | MIT, as TranPy |
| `cases/germany.xlsx` | ANDES dynamic case of the German transmission grid | Built by `tranpy.grids.pantagruel` from PanTaGruEl, [Zenodo record 2642175](https://zenodo.org/records/2642175) | Terms of the Zenodo record; cite PanTaGruEl when used |
| `neighbours/inertia.csv` | Kinetic energy of neighbouring countries per operating hour | Derived from ENTSO-E Transparency Platform A75 (actual generation per production type) and the ENTSO-E RoCoF report v17 (2020); the source is given per row | ENTSO-E Transparency terms of use; cite the ENTSO-E Transparency Platform |
| `neighbours/shortcircuit.csv` | Short-circuit power at the border nodes | Estimates by the TranPy authors, with the reasoning per row | MIT, as TranPy |
| `registry.json` | Names, checksums and download addresses of the published datasets and models | TranPy authors | MIT, as TranPy |
