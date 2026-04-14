from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from diffusion_model_score.config import load_config
from diffusion_model_score.data import build_manifest
from diffusion_model_score.evaluation import (
    reconstruct_panel,
    screen_reconstruction_dataset,
    smoke_test_reconstruction,
)
from diffusion_model_score.training import train
from diffusion_model_score.utils import ensure_dir


def _base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    return parser


def main_prepare_manifest() -> None:
    args = _base_parser("Prepare panel manifest.").parse_args()
    config = load_config(args.config)
    manifest_path = Path(config["paths"]["manifest_path"])
    ensure_dir(manifest_path.parent)
    manifest = build_manifest(config["paths"]["data_dir"], manifest_path)
    print(f"Wrote manifest with {len(manifest)} rows to {manifest_path}")


def main_inspect_dataset() -> None:
    args = _base_parser("Inspect dataset manifest.").parse_args()
    config = load_config(args.config)
    manifest_path = Path(config["paths"]["manifest_path"])
    df = pd.read_csv(manifest_path)
    summary = {
        "rows": int(len(df)),
        "figures": int(df["fig_name"].nunique()),
        "schemas": df["schema_name"].value_counts().to_dict(),
        "num_channels": df["num_channels"].value_counts().sort_index().to_dict(),
    }
    print(json.dumps(summary, indent=2))


def main_train() -> None:
    args = _base_parser("Train metadata-conditioned diffusion model.").parse_args()
    config = load_config(args.config)
    output_dir = ensure_dir(config["paths"]["output_dir"])
    with (output_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    train(config)


def main_reconstruct_panel() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct a single panel from digitized traces.")
    parser.add_argument("--panel-dir", required=True, help="Path to a panel directory, e.g. data/Fig_14/Fig_14.1")
    parser.add_argument("--preview-output", required=False, help="Optional path for a saved preview image.")
    args = parser.parse_args()

    result, _ = reconstruct_panel(panel_dir=args.panel_dir, preview_output_path=args.preview_output)
    print(json.dumps(result.to_dict(), indent=2))


def main_smoke_test_reconstruction() -> None:
    args = _base_parser("Run reconstruction smoke tests across panels.").parse_args()
    config = load_config(args.config)
    recon_cfg = config["reconstruction"]
    results = smoke_test_reconstruction(
        data_dir=config["paths"]["data_dir"],
        output_dir=config["paths"]["output_dir"],
        max_panels=recon_cfg.get("max_panels"),
        save_previews=bool(recon_cfg.get("save_previews", True)),
        preview_count=int(recon_cfg.get("preview_count", 8)),
        line_widths=list(recon_cfg.get("line_widths", [1, 2, 3, 4])),
        x_left_deltas=list(recon_cfg.get("x_left_deltas", [-8, 0, 8])),
        x_right_deltas=list(recon_cfg.get("x_right_deltas", [-12, 0, 12])),
        amplitude_scale_multipliers=list(
            recon_cfg.get("amplitude_scale_multipliers", [0.9, 1.0, 1.1])
        ),
        y_offset_deltas=list(recon_cfg.get("y_offset_deltas", [-4, 0, 4])),
    )
    print(
        json.dumps(
            {
                "panel_count": int(len(results)),
                "mean_ssim_trace_crop": float(results["ssim_trace_crop"].mean()),
                "median_ssim_trace_crop": float(results["ssim_trace_crop"].median()),
                "mean_iou": float(results["iou"].mean()),
                "median_iou": float(results["iou"].median()),
            },
            indent=2,
        )
    )


def main_screen_reconstruction_dataset() -> None:
    args = _base_parser("Run reconstruction screening across the full dataset.").parse_args()
    config = load_config(args.config)
    recon_cfg = config["reconstruction"]
    panel_results, figure_results = screen_reconstruction_dataset(
        data_dir=config["paths"]["data_dir"],
        output_dir=config["paths"]["output_dir"],
        max_panels=recon_cfg.get("max_panels"),
        line_widths=list(recon_cfg.get("line_widths", [1, 2, 3, 4])),
        x_left_deltas=list(recon_cfg.get("x_left_deltas", [-8, 0, 8])),
        x_right_deltas=list(recon_cfg.get("x_right_deltas", [-12, 0, 12])),
        amplitude_scale_multipliers=list(
            recon_cfg.get("amplitude_scale_multipliers", [0.9, 1.0, 1.1])
        ),
        y_offset_deltas=list(recon_cfg.get("y_offset_deltas", [-4, 0, 4])),
    )
    print(
        json.dumps(
            {
                "panel_count": int(len(panel_results)),
                "figure_count": int(len(figure_results)),
                "mean_ssim_trace_crop": float(panel_results["ssim_trace_crop"].mean()),
                "median_ssim_trace_crop": float(panel_results["ssim_trace_crop"].median()),
                "mean_iou": float(panel_results["iou"].mean()),
                "output_dir": str(Path(config["paths"]["output_dir"]).resolve()),
            },
            indent=2,
        )
    )
