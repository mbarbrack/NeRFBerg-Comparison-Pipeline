# NeRFberg

A modular pipeline for 3D reconstruction and geometric measurement of iceberg sails using drone imagery. Compares two reconstruction approaches — COLMAP-based Multi-View Stereo (MVS) and NeRF-based neural rendering (nerfacto via nerfstudio) — with quantitative geometric metrics.

Developed at the University of Rhode Island under PI Indrani Mandal.

---

## Overview

```
Drone frames → COLMAP sparse → COLMAP MVS dense ──────────────────┐
                   └──────────→ NeRF training → point cloud export ──→ comparison + measurements
```

| Stage | Script | Description |
|-------|--------|-------------|
| 00 | `00_estimate_scale.py` | Local Flask UI for GPS-based scale calibration |
| 01 | `01_process.py` | COLMAP sparse reconstruction via ns-process-data |
| 01b | `01b_dense.py` | COLMAP MVS dense reconstruction (PatchMatchStereo) |
| 02 | `02_train.py` | NeRF training (nerfacto, 30k steps) |
| 03 | `03_export.py` | NeRF point cloud export (1M points with normals) |
| 04 | `04_compare.py` | Geometric comparison + iceberg measurements |

**Outputs per iceberg:**
- `colmap/dense/0/fused.ply` — COLMAP dense point cloud
- `exports/pointcloud/point_cloud.ply` — NeRF point cloud
- `exports/iceberg_mesh.ply` — Poisson surface mesh
- `comparison_metrics.json` — Chamfer, Hausdorff, PSNR, SSIM, volume, surface area, height, length
- `eval_metrics.json` — PSNR/SSIM from ns-eval

---

## Requirements

- [nerfstudio](https://docs.nerf.studio/) (nerfacto, ns-train, ns-export, ns-eval, ns-process-data)
- COLMAP with CUDA support
- Open3D
- Python 3.10+
- CUDA 12.1
- SLURM cluster with A100 GPU (for HPC runs)

See `environment.yml` for the full conda environment.

---

## Repository Structure

```
nerfberg/
├── README.md
├── environment.yml
├── .gitignore
├── pipeline/                  # all scripts — tracked by git
│   ├── 00_estimate_scale.py
│   ├── 01_process.py
│   ├── 01b_dense.py
│   ├── 02_train.py
│   ├── 03_export.py
│   ├── 04_compare.py
│   ├── run_pipeline.sh
│   └── utils/
│       └── helpers.py
├── projects/                  # per-iceberg outputs — gitignored
│   └── .gitkeep
└── docs/
    ├── pipeline_overview.md
    ├── unity_setup.md
    └── known_issues.md
```

On Unity HPC, `pipeline/` maps to:
```
/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/pipeline/
```
And `projects/` maps to:
```
/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/projects/
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/nerfberg.git
cd nerfberg
```

### 2. Create the conda environment

```bash
conda env create -f environment.yml
conda activate nerfstudio
```

### 3. Prepare your data

Frames should be preprocessed (edge-ratio filtered, downsampled to ~300 frames) and placed at:

```
data/<iceberg_name>/frames/     # input frames (frame_000000.jpg, ...)
data/<iceberg_name>/masks/      # per-frame masks (frame_000000.png, ...)
```

### 4. Estimate scale (local, requires GUI)

Run the Flask scale estimation tool locally before submitting to HPC:

```bash
python pipeline/00_estimate_scale.py --image data/<iceberg>/frames/frame_000000.jpg --unit m
```

Open `localhost:5050`, click two points of known real-world distance, save. This writes `projects/<iceberg>/scale_factor.json`.

---

## Running on Unity HPC

### Full pipeline run

```bash
sbatch pipeline/run_pipeline.sh --iceberg iceberg_01
```

### Resume from a specific stage

```bash
sbatch pipeline/run_pipeline.sh --iceberg iceberg_01 --start-at 02
```

Available stage values: `01`, `01b`, `02`, `03`, `04`

### SLURM resource allocation

The pipeline is configured for:
- Partition: `gpu`
- GPU: 1x A100
- CPUs: 16
- Memory: 48GB
- Time limit: 12 hours

Typical wall time: 3–4 hours for ~300 frames.

---

## Output Metrics

**Geometric comparison (stage 04):**

| Metric | Description |
|--------|-------------|
| Chamfer Distance | Average nearest-neighbor distance between point clouds (overall similarity) |
| Hausdorff Distance | Worst-case localized discrepancy (sensitive to floaters/outliers) |
| Agreement Score | % of points within τ=0.05 threshold |
| COLMAP→NeRF mean | Does NeRF capture COLMAP geometry? |
| NeRF→COLMAP median | Is NeRF output close to COLMAP? (median is robust to floaters) |

**Render quality (ns-eval):**

| Metric | Description |
|--------|-------------|
| PSNR | Peak signal-to-noise ratio (higher = better, typical good NeRF: 25–30 dB) |
| SSIM | Structural similarity (0–1, higher = better) |
| LPIPS | Perceptual similarity (lower = better) |

**Iceberg measurements (from Poisson mesh):**

Volume, surface area, height (Y), length (XZ), bounding box — all scaled to real-world meters via `scale_factor.json`.

---

## Known Limitations

- NeRF floaters (sky/water confusion) inflate Hausdorff distance — per-frame mask support is a planned improvement
- Scale factor is GPS-derived from two clicked points; accuracy depends on reference distance quality
- Mesh watertightness not guaranteed at Poisson depth=9; increase `--poisson-depth` or decrease `--density-quantile` for complex geometry
- `patch_match_stereo` geometric consistency pass has known SIGABRT issues on some Unity GPU nodes — see `docs/known_issues.md`

---

## Citation

If you use this pipeline, please cite:

```
@misc{nerfberg2026,
  author = {Barbrack, Matt and McKenzie, Liam and Mandal, Indrani},
  title  = {NeRFberg: 3D Reconstruction and Geometric Measurement of Iceberg Sails},
  year   = {2026},
  url    = {https://github.com/<your-username>/nerfberg}
}
```
