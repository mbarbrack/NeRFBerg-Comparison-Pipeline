# Known Issues & Fixes

A record of bugs encountered during development and the fixes applied. Useful for debugging future runs on new icebergs or after environment updates.

---

## patch_match_stereo SIGABRT (exit 134)

**Symptom:** `01b_dense.py` crashes on the geometric consistency pass with exit code 134 (SIGABRT) and a log line like:
```
Check failed: file.is_open() .../stereo/depth_maps/frame_00183.jpg.photometric.bin
```

**Cause:** Stale depth maps from a previous run at a different `max_image_size` remain in `stereo/depth_maps/`. When geometric consistency re-runs, COLMAP tries to load old depth maps whose dimensions don't match the freshly undistorted images, causing an assertion failure.

**Fix:** `01b_dense.py` now clears and recreates `stereo/depth_maps/` before calling `patch_match_stereo`:
```python
depth_maps_dir = dense_workspace / "stereo" / "depth_maps"
if depth_maps_dir.exists():
    shutil.rmtree(depth_maps_dir)
    depth_maps_dir.mkdir()
```

**Note:** Do not delete the entire `stereo/` directory — `image_undistorter` writes `patch-match.cfg` there and `patch_match_stereo` needs it to know which images to process.

**Fallback:** If the geometric consistency pass still crashes on a given node, use `--no-geom-consistency`. This fuses photometric depth maps instead (slightly lower quality but functionally equivalent for iceberg geometry).

---

## NeRF training output saved to wrong directory

**Symptom:** After training, `ls projects/<iceberg>/outputs/nerfacto/` is empty or shows only old runs. The new model lands somewhere like `outputs/iceberg_test/nerfacto/<timestamp>/` instead.

**Cause:** nerfstudio's default `--output-dir` is relative to the shell's working directory (`$BASE` in SLURM), and it appends `experiment_name` (which defaults to the data directory name) creating an extra subdirectory layer.

**Fix:** `02_train.py` now sets `--output-dir` and `--experiment-name ""` explicitly:
```python
output_dir = str(Path(data_dir) / "outputs")
command = f'ns-train {model_type} --output-dir "{output_dir}" --experiment-name "" --data "{data_dir}"'
```

---

## ns-eval / ns-export crash: size mismatch in state_dict

**Symptom:** ns-eval or ns-export crashes with:
```
RuntimeError: size mismatch for field.embedding_appearance.embedding.weight:
copying a param with shape torch.Size([74, 32]) ... shape in current model is torch.Size([152, 32])
```

**Cause:** The CONFIG glob (`ls -t outputs/nerfacto/*/config.yml`) picks up the wrong (older) config because the `sed` patch that runs after training touches the old file's modification timestamp, making it appear newer than the freshly trained one. Resolved by the `--output-dir` + `--experiment-name ""` fix above, which ensures each run creates a new timestamped directory.

---

## NERFSTUDIO_NUM_WORKERS hang

**Symptom:** Training hangs indefinitely at:
```
Auto image downscale factor of 1
```

**Cause:** nerfstudio's default dataloader uses multiple workers which conflict with Unity's process isolation.

**Fix:** Set in `run_pipeline.sh`:
```bash
export NERFSTUDIO_NUM_WORKERS=0
```

---

## pymeshlab Qt5 ImportError

**Symptom:** ns-export crashes with a Qt5 import error from pymeshlab inside nerfstudio's `exporter_utils.py` or `tsdf_utils.py`.

**Fix:** Patched nerfstudio source files with `try/except` around the pymeshlab import:
```python
try:
    import pymeshlab
except ImportError:
    pymeshlab = None
```

Files patched:
- `.conda/envs/nerfstudio/lib/python3.10/site-packages/nerfstudio/exporter/exporter_utils.py`
- `.conda/envs/nerfstudio/lib/python3.10/site-packages/nerfstudio/exporter/tsdf_utils.py`

---

## --vis disabled no longer valid

**Symptom:** ns-train fails with:
```
invalid choice 'disabled' for argument '--vis'
```

**Cause:** Newer versions of nerfstudio removed `disabled` as a valid `--vis` option.

**Fix:** Changed to `--vis tensorboard` in `run_pipeline.sh`. The `--vis disabled` hardcoded line was also removed from `02_train.py`.

---

## COLMAP undistorter/PatchMatchStereo dimension mismatch

**Symptom:** Stereo fusion crashes with height/depth map dimension mismatch (e.g., height 1126 vs depth map 1124).

**Cause:** `max_image_size` was set differently between `image_undistorter` and `patch_match_stereo`, causing COLMAP to produce depth maps at slightly different resolutions depending on image aspect ratios.

**Fix:** Standardized `max_image_size=1920` in both steps in `01b_dense.py`. Both steps must always use the same value.

---

## Per-frame mask support not available via ns-process-data

**Symptom:** Passing `--mask-path` to `ns-process-data` fails with "Unrecognized options".

**Cause:** This version of nerfstudio's `ns-process-data` CLI does not expose per-frame mask support. The underlying `colmap_utils.py` has a `camera_mask_path` parameter but it only supports a single static mask applied to all frames, not per-frame masks.

**Status:** Pending — requires refactoring stage 01 to call COLMAP directly (bypassing `ns-process-data`) to pass `--ImageReader.mask_path` with per-frame masks from Liam's preprocessing.

---

## Pending Issues

| Issue | Status | Notes |
|-------|--------|-------|
| Per-frame mask support | Pending | Requires stage 01 refactor to call COLMAP directly |
| Real metric scale factors | Pending | Blocked on DJI source files from Indrani for GPS-based calibration |
| Mesh not watertight | Known | Try `--poisson-depth 10` and `--density-quantile 0.02` for complex geometry |
