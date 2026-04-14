from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def _panel_record(panel_dir: Path) -> dict:
    csv_path = next(panel_dir.glob("*.csv"))
    metadata_path = next(panel_dir.glob("*.metadata.json"))
    signal_json_path = next(
        path for path in panel_dir.glob("*.json") if not path.name.endswith(".metadata.json")
    )
    image_path = next(path for path in panel_dir.glob("*.png") if "_binarizada" not in path.name)
    binarized_path = next(path for path in panel_dir.glob("*_binarizada.png"))

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    signal_df = pd.read_csv(csv_path, usecols=["time", "voltage"])
    signal_df["voltage"] = pd.to_numeric(signal_df["voltage"], errors="coerce")

    time_min = float(signal_df["time"].min())
    time_max = float(signal_df["time"].max())

    fig_name = panel_dir.parent.name
    panel_name = panel_dir.name
    schema_name = metadata.get("esquema_usado", "unknown")
    labels = metadata.get("etiquetas", [])

    return {
        "fig_name": fig_name,
        "panel_name": panel_name,
        "panel_id": f"{fig_name}/{panel_name}",
        "image_path": str(image_path.resolve()),
        "binarized_image_path": str(binarized_path.resolve()),
        "csv_path": str(csv_path.resolve()),
        "metadata_json_path": str(metadata_path.resolve()),
        "signal_json_path": str(signal_json_path.resolve()),
        "schema_name": schema_name,
        "num_channels": int(metadata.get("num_canales", len(labels))),
        "label_count": int(len(labels)),
        "labels_joined": "|".join(labels),
        "sample_count": int(len(signal_df)),
        "duration_seconds": float(time_max - time_min),
        "voltage_mean": float(signal_df["voltage"].mean(skipna=True)),
        "voltage_std": float(signal_df["voltage"].std(skipna=True)),
        "voltage_min": float(signal_df["voltage"].min(skipna=True)),
        "voltage_max": float(signal_df["voltage"].max(skipna=True)),
    }


def build_manifest(data_dir: str | Path, output_csv: str | Path) -> pd.DataFrame:
    data_path = Path(data_dir)
    panel_dirs = sorted(
        panel
        for fig_dir in data_path.glob("Fig_*")
        if fig_dir.is_dir()
        for panel in fig_dir.iterdir()
        if panel.is_dir()
    )

    records = [_panel_record(panel_dir) for panel_dir in tqdm(panel_dirs, desc="Indexing panels")]
    manifest = pd.DataFrame.from_records(records).sort_values(["fig_name", "panel_name"]).reset_index(
        drop=True
    )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    return manifest

