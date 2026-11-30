# Grid builder data

| Folder | Content | Source | Licence |
|---|---|---|---|
| `germany/` | Hand-curated corrections and facts for the German grid: circuit status, line corrections, split sites, plant connections, substation locations and aliases, offshore farms and connections | Public sources, cited per row in the `evidence` column (operator and project pages, Wikipedia, official orthophotos) | Facts with attribution; CC BY 4.0 for the compilation |
| `neighbours/substations.csv` | Locations of substations abroad at the German border | Public sources, cited per row | Facts with attribution; CC BY 4.0 for the compilation |
| `cgmes/` | CGMES 3.0 RDFS schema, unmodified | ENTSO-E Application Profiles Library, see `cgmes/SOURCE.md` | Apache 2.0 |

The builder reads further source data at run time that is not stored here, for example
OpenStreetMap (ODbL), the Marktstammdatenregister, the JAO Core Static Grid Model and the
ENTSO-E Transparency Platform. Each keeps its own terms.
