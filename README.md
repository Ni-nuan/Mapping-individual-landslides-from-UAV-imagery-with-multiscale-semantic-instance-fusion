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

## Map a new orthomosaic

[Download the SlideSIF checkpoint](weights/SlideSIF.pt) (46.15 MB). It includes the YOLO26s-Seg detector and the trained prototype refinement layers. A full clone already contains this file.

1. Download [LSDFormer_LS77K.pth](https://huggingface.co/ZijinFu/lsdetector-weights/blob/bd894aac83689e52001d1bc11da3150009a73339/LSDFormer_LS77K.pth) separately for the frozen semantic branch.
2. Add the root of the [LSDetector checkout](https://github.com/klaus2023/LSDetector/tree/38686e85cefd53ea56fb3b8ac7c62b05b6582777) to `PYTHONPATH` so Python can import `lsd_app`.
3. In the replay environment, install a CUDA build of PyTorch 2.8.0 with torchvision 0.23.0, then run

```bash
python -m pip install ultralytics==8.4.37 shapely==2.1.2 opencv-python==5.0.0.93
python map_scene.py rgb.tif LSDFormer_LS77K.pth output
```

Use a north-up 0.5 m GeoTIFF in a projected CRS with metre units, uint8 RGB in bands 1–3, a valid-data mask and dimensions divisible by ten. Choose a new output directory. The Zixing configuration writes `labels.tif` at 5 m resolution (−1 invalid, 0 background), `objects.csv` with areas in m² and cross-view support, and reusable prediction files. Support determines rank and does not estimate a calibrated probability.

The loader verifies both checkpoints before loading. The SlideSIF SHA-256 digest is `69303745625be000144ed4e16cc971fdb336c7802e3df90e32e151c83700a45b`.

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

## License

The SlideSIF model and inventory code and the weights in `weights/` are released under [GNU AGPL v3.0](LICENSE). The detector extends [Ultralytics YOLO26s-Seg](https://github.com/ultralytics/ultralytics/tree/v8.4.37) with domain-conditioned residual prototype refinement. This license does not relicense the data or the external LSDetector software and weights. Those materials retain their respective terms above.
