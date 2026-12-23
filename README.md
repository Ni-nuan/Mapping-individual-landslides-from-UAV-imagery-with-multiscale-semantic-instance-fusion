# SlideSIF: Unifying individual landslide recognition and spatial extent delineation from UAV imagery

SlideSIF maps individual landslides and the terrain they cover. Within each image window, landslide-specific semantic features refine the shared mask prototypes. Across the scene, mask proposals from four physical fields of view help separate touching landslides, refine outlines and recover omitted terrain while preserving existing object labels.

## Reproduce the Zixing inventory

From the repository root, use Python 3.12 in a fresh environment. These commands run on the CPU with the included UAV3 predictions.

```bash
python -m pip install -r requirements.txt
python inventory.py
python evaluate.py
python figures.py
```

- `inventory.py` reconstructs the 5 m inventory from the base mosaic and 16 views, then checks every object label and support score against the archived output. The learned partition gate is stored in `weights/partition.json`.
- `evaluate.py` recomputes the SlideSIF row for UAV3 in Tables 2–3. The inventory contains **1,161 objects** covering **1.7605 km²**. Recovery reduced combined omission and commission by **9,686 m²** with unchanged object count and instance F1.
- `figures.py` writes **Fig. 6** (four recovery examples) and **Fig. 7** (spatial agreement, size distribution and 371 common matches) as PDF and PNG in the working directory. It uses Times New Roman when available.

## Paper data

| Files in `data/` | Contents |
| --- | --- |
| `evidence/` | Base probability, valid cells and native instance IDs, plus sparse masks and mean semantic fields for 640, 400, 320 and 200 m windows. File suffixes 5, 8, 10 and 16 give samples per 5 m cell. |
| `UAV3.npz`, `reference.npz` | Inventory grids, SlideSIF support indexed by ID, fractional reference coverage and per-object intersections. Zero is background. Use `valid` to exclude cells outside the scene. |
| `Size_classes.csv`, `Common_matches.csv` | Fig. 7 source values. Bins 0–4 have upper limits of 200, 500, 2,000, 10,000 m² and infinity. Size shares use individual areas. Spatial disagreement uses the reference union. |
| `Table2.csv` through `Table6.csv` | Values at manuscript precision for the scene comparisons, controls and inventory statistics. Table 5 is split into panels A and B. Scores are percentages. |

UAV3 was a development-stage evaluation scene. The eastern Atsuma entries are summary values after common western-sector selection for all five systems. LSY-LF is our late-fusion configuration. The replay covers UAV3 only.

## Sources

The 5 m reference grids and area summaries were derived from the [RLZX dataset](https://doi.org/10.6084/m9.figshare.27960762.v1) by Fu, Wang, Ma, You and Feng ([2025](https://doi.org/10.1038/s41597-025-05670-w)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The grids preserve fractional intersections after rasterization. Original imagery and vector files remain with the data providers.

The semantic branch uses [LSDFormer](https://doi.org/10.1007/s10346-026-02733-w) by Fu et al. via [LSDetector](https://github.com/klaus2023/LSDetector). Landslide77K includes RLZX. Please cite the original work and observe the [LSDetector academic non-commercial terms](https://github.com/klaus2023/LSDetector/blob/main/LICENSE-NC.md).
