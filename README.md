# diffusion_model_score

Reproducible Python project for evaluating how well digitized EEG-style traces can be mapped back into the geometry of their original binarized figures.

The core idea is:

1. Start from a digitized trace file such as `fig_141.csv`.
2. Re-render those traces into image space.
3. Compare the rendered image against the original binarized figure such as `fig_141_binarizada.png`.
4. Use overlap metrics and SSIM to quantify digitalization quality.

This repository is organized so someone can clone it, install the environment, point it at the expected `data/` layout, and run the scoring pipeline without needing extra instructions.

## What This Repo Does

- Reconstructs binarized figures from digitized CSV traces.
- Aligns digitized traces to the original figure row layout.
- Scores the reconstruction with:
  - `precision`
  - `recall`
  - `f1`
  - `iou`
  - `ssim_trace_crop`
- Saves reconstructed renderings and overlay previews.
- Produces per-panel and per-figure reports for dataset-wide screening.

## Repository Layout

```text
diffusion_model_score/
|-- configs/
|-- data/
|-- requirements/
|-- scripts/
|-- src/diffusion_model_score/
|   |-- data/
|   |-- evaluation/
|   |-- models/
|   `-- training/
|-- tests/
|-- .gitignore
|-- pyproject.toml
`-- README.md
```

## What The `data/` Folder Must Contain

The project expects the raw data to stay under `data/` in this structure:

```text
data/
|-- Fig_14/
|   |-- Fig_14.1/
|   |   |-- fig_141.csv
|   |   |-- fig_141.json
|   |   |-- fig_141.metadata.json
|   |   |-- fig_141.png
|   |   `-- fig_141_binarizada.png
|   |-- Fig_14.2/
|   `-- ...
|-- Fig_15/
`-- ...
```

Each panel folder should contain:

- `*.csv`
  The digitized traces. This is the key file used for re-rendering.
- `*.metadata.json`
  Metadata with channel count and labels.
- `*_binarizada.png`
  The original binarized figure used as the target for comparison.
- `*.png`
  The original non-binarized figure panel.
- `*.json`
  Optional extra digitized signal representation. Not required by the scoring API, but useful context.

Minimum required files for scoring:

- a digitized CSV
- a binarized target image
- metadata JSON is strongly recommended

If `metadata.json` is missing, the code can still run, but it will infer the expected trace count from the CSV, which is less trustworthy for incomplete digitizations.

## Environment Setup

Create the environment:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_env.ps1 -Cuda cu128
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Freeze the exact installed packages if needed:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\freeze_requirements.ps1
```

## Install Expectations

This repo is designed for Windows + PowerShell and uses a local `.venv`.

The current environment includes:

- `torch` with CUDA support
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-image`
- `scipy`
- `pytest`

The lockfile is stored in `requirements/lock.txt`.

## Quick Start

Prepare a manifest from the raw data:

```powershell
python .\scripts\prepare_manifest.py --config .\configs\train_example.yaml
```

Inspect the indexed dataset:

```powershell
python .\scripts\inspect_dataset.py --config .\configs\train_example.yaml
```

## Main Scoring APIs

### 1. Score One Panel Directory

Use this when your files already live inside a standard panel folder:

```python
from diffusion_model_score.evaluation import reconstruct_panel

result, rendered = reconstruct_panel("data/Fig_14/Fig_14.1")
print(result.to_dict())
```

This function automatically finds:

- the CSV
- the metadata JSON
- the binarized image

### 2. Score A CSV Against A Binarized Image

Use this when you want direct file control:

```python
from diffusion_model_score.evaluation import score_csv_against_binarized

result, rendered = score_csv_against_binarized(
    csv_path="data/Fig_14/Fig_14.1/fig_141.csv",
    binarized_image_path="data/Fig_14/Fig_14.1/fig_141_binarizada.png",
    metadata_path="data/Fig_14/Fig_14.1/fig_141.metadata.json",
    panel_id="Fig_14/Fig_14.1",
)

print(result.to_dict())
```

Returned metrics include:

- `precision`
- `recall`
- `f1`
- `iou`
- `ssim_trace_crop`

Important interpretation note:

- `ssim_trace_crop` is usually the most useful similarity score for this project.
- It compares only the trace region, which is better when scale bars or annotations are not represented in the CSV.
- Low scores can reflect incomplete digitization, not just poor rendering.

## Command-Line Workflows

### Reconstruct One Panel

```powershell
python .\scripts\reconstruct_panel.py --panel-dir .\data\Fig_14\Fig_14.1 --preview-output .\outputs\single_panel_preview.png
```

### Smoke Test On A Subset

```powershell
python .\scripts\smoke_test_reconstruction.py --config .\configs\reconstruction_smoke.yaml
```

This writes a small evaluation batch with metrics and optional previews.

### Full Dataset Screening

```powershell
python .\scripts\screen_reconstruction_dataset.py --config .\configs\reconstruction_full.yaml
```

This is the main reporting command for the full dataset.

## What The Full Screening Produces

Running the full screening writes:

- `outputs/reconstruction_full/panel_metrics.csv`
  One row per panel.
- `outputs/reconstruction_full/figure_report.csv`
  Aggregated report per top-level figure folder such as `Fig_14`.
- `outputs/reconstruction_full/figure_report.json`
  Same figure-level report in JSON form.
- `outputs/reconstruction_full/overall_summary.json`
  Dataset-wide summary.
- `outputs/reconstruction_full/renders/...`
  Rendered binary masks reconstructed from the CSV.
- `outputs/reconstruction_full/previews/...`
  Overlay previews comparing target vs reconstructed image.

Figure-level report fields include:

- number of panels
- fraction of panels with complete digitization
- mean / median / minimum `ssim_trace_crop`
- mean / median / minimum `iou`
- mean `f1`
- mean `precision`
- mean `recall`

## How The Reconstruction Works

The scoring pipeline currently does the following:

1. Loads the digitized CSV.
2. Loads the target binarized figure.
3. Detects the trace baselines directly from the target image.
4. Maps channel IDs back to the correct trace rows.
5. Fits horizontal and amplitude scaling.
6. Renders the digitized traces back into image space.
7. Searches a small parameter grid for the best local match.
8. Scores the final rendering against the target.

This is designed to support your later goal of using SSIM as a quality-control measure for digitalization fidelity.

## Reproducibility Rules

- Raw data should remain in `data/`.
- Generated files belong in `outputs/` or `artifacts/`.
- Do not commit `.venv/`.
- Do not commit generated reports unless you intentionally want benchmark artifacts in version control.
- Source code belongs in `src/`.
- Runnable entrypoints belong in `scripts/`.
- Configurable runs should be driven by YAML files in `configs/`.

## What To Commit To GitHub

Recommended files to commit:

- `README.md`
- `pyproject.toml`
- `.gitignore`
- `requirements/base.txt`
- `requirements/lock.txt`
- `configs/`
- `scripts/`
- `src/`
- `tests/`

Usually do not commit:

- `.venv/`
- `outputs/`
- `artifacts/`
- temporary previews
- local caches

For the `data/` folder:

- If the dataset is private or too large, do not commit the raw data itself.
- In that case, keep the folder structure expectation documented exactly as above.
- If you share the repo without raw data, users should populate `data/` with the same structure before running the scoring commands.

## Verification Status

The repository includes tests for:

- single-panel reconstruction
- file-based scoring through `score_csv_against_binarized(...)`
- report generation through the screening pipeline

Run tests with:

```powershell
python -m pytest -q
```

## Current Limitations

- Some panels are only partially digitized, so low scores can be expected even with correct rendering.
- The current renderer is optimized for the existing dataset structure and EEG-style stacked traces.
- The full dataset screening can take a while because it saves images and evaluates every panel.

## Next Recommended Improvements

- Add a manifest-driven batch scoring mode for arbitrary file lists.
- Cache detected baseline geometry so repeated screening runs are faster.
- Add explicit flags for score thresholds and automatic outlier reporting.
- Export a compact HTML report with embedded preview thumbnails.
