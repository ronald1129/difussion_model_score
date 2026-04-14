from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.signal import find_peaks
from skimage.metrics import structural_similarity

from diffusion_model_score.utils import ensure_dir


@dataclass
class ReconstructionResult:
    panel_dir: str
    panel_id: str
    metadata_expected_traces: int
    digitized_traces: int
    detected_trace_peaks: int
    x_left: int
    x_right: int
    amplitude_scale: float
    line_width: int
    amplitude_scale_multiplier: float
    y_offset_delta: float
    precision: float
    recall: float
    f1: float
    iou: float
    ssim_trace_crop: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def _panel_paths(panel_dir: str | Path) -> dict[str, Path]:
    panel_path = Path(panel_dir)
    signal_csv_path = next(panel_path.glob("*.csv"))
    metadata_path = next(panel_path.glob("*.metadata.json"))
    image_path = next(path for path in panel_path.glob("*.png") if "_binarizada" not in path.name)
    binarized_path = next(path for path in panel_path.glob("*_binarizada.png"))
    return {
        "panel_dir": panel_path,
        "signal_csv_path": signal_csv_path,
        "metadata_path": metadata_path,
        "image_path": image_path,
        "binarized_path": binarized_path,
    }


def _load_inputs(
    csv_path: str | Path,
    binarized_image_path: str | Path,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    df = pd.read_csv(csv_path).dropna(subset=["voltage"]).copy()
    if metadata_path is not None:
        with Path(metadata_path).open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    else:
        metadata = {
            "num_canales": int(df["channel"].nunique()),
            "etiquetas": sorted(df["label"].dropna().astype(str).unique().tolist()),
            "esquema_usado": "unknown",
        }
    target_binary = np.array(Image.open(binarized_image_path).convert("L")) < 128
    return df, metadata, target_binary


def _load_panel(panel_dir: str | Path) -> tuple[pd.DataFrame, dict, np.ndarray]:
    paths = _panel_paths(panel_dir)
    return _load_inputs(
        csv_path=paths["signal_csv_path"],
        binarized_image_path=paths["binarized_path"],
        metadata_path=paths["metadata_path"],
    )


def _detect_trace_peaks(binary_mask: np.ndarray, expected_traces: int) -> np.ndarray:
    row_counts = binary_mask.sum(axis=1)
    distance = max(10, int(binary_mask.shape[0] / (expected_traces * 1.5)))
    prominence = max(20, int(row_counts.max() * 0.08))

    peaks, _ = find_peaks(row_counts, distance=distance, prominence=prominence)
    if len(peaks) < expected_traces:
        peaks, _ = find_peaks(row_counts, distance=max(8, distance // 2), prominence=max(8, prominence // 2))

    if len(peaks) > expected_traces:
        strongest = np.argsort(row_counts[peaks])[-expected_traces:]
        peaks = np.sort(peaks[strongest])
    return peaks


def _estimate_x_bounds(binary_mask: np.ndarray, peaks: np.ndarray) -> tuple[int, int]:
    left_edges: list[int] = []
    right_edges: list[int] = []
    for peak in peaks:
        band = binary_mask[max(0, peak - 8) : min(binary_mask.shape[0], peak + 9), :]
        cols = np.where(band.any(axis=0))[0]
        if cols.size == 0:
            continue
        left_edges.append(int(cols.min()))
        right_edges.append(int(cols.max()))

    left = int(np.median(left_edges))
    right = int(np.quantile(right_edges, 0.8))
    return left, right


def _fit_amplitude_scale(df: pd.DataFrame, peaks: np.ndarray) -> tuple[float, pd.DataFrame]:
    channel_summary = (
        df.groupby("channel")
        .agg(voltage_mean=("voltage", "mean"))
        .reset_index()
        .sort_values("channel")
        .reset_index(drop=True)
    )
    baselines: list[float] = []
    filtered_rows = []
    for row in channel_summary.itertuples(index=False):
        peak_index = int(row.channel) - 1
        if 0 <= peak_index < len(peaks):
            baselines.append(float(peaks[peak_index]))
            filtered_rows.append((int(row.channel), float(row.voltage_mean), float(peaks[peak_index])))

    channel_summary = pd.DataFrame(filtered_rows, columns=["channel", "voltage_mean", "baseline_y"])
    matched = len(channel_summary)

    coeffs = np.polyfit(
        channel_summary["voltage_mean"].to_numpy()[:matched],
        channel_summary["baseline_y"].to_numpy()[:matched],
        1,
    )
    return float(coeffs[0]), channel_summary


def _render_from_mapping(
    df: pd.DataFrame,
    canvas_shape: tuple[int, int],
    x_left: int,
    x_right: int,
    channel_summary: pd.DataFrame,
    amplitude_scale: float,
    line_width: int,
    y_offset_delta: float,
) -> np.ndarray:
    height, width = canvas_shape
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    time_min = float(df["time"].min())
    time_max = float(df["time"].max())
    channel_map = {
        int(row.channel): (float(row.voltage_mean), float(row.baseline_y))
        for row in channel_summary.itertuples(index=False)
    }

    for _, group in df.groupby("channel"):
        group = group.sort_values("time")
        channel_id = int(group["channel"].iloc[0])
        voltage_mean, baseline_y = channel_map[channel_id]
        x_values = (
            (group["time"].to_numpy() - time_min) / max(time_max - time_min, 1e-8) * (x_right - x_left) + x_left
        )
        y_values = baseline_y + amplitude_scale * (group["voltage"].to_numpy() - voltage_mean) + y_offset_delta
        points = [(float(x), float(y)) for x, y in zip(x_values, y_values)]
        draw.line(points, fill=0, width=line_width)

    return np.array(canvas) < 128


def _trace_crop_bounds(binary_mask: np.ndarray, peaks: np.ndarray, x_left: int, x_right: int) -> tuple[slice, slice]:
    if len(peaks) > 1:
        spacing = int(np.median(np.diff(peaks)))
    else:
        spacing = max(20, binary_mask.shape[0] // 20)
    half_band = max(12, spacing // 2)
    y_min = max(0, int(peaks.min()) - half_band)
    y_max = min(binary_mask.shape[0], int(peaks.max()) + half_band)
    x_min = max(0, x_left - 5)
    x_max = min(binary_mask.shape[1], x_right + 5)
    return slice(y_min, y_max), slice(x_min, x_max)


def _score_binary(predicted: np.ndarray, target: np.ndarray, crop_rows: slice, crop_cols: slice) -> dict[str, float]:
    pred_crop = predicted[crop_rows, crop_cols]
    target_crop = target[crop_rows, crop_cols]

    intersection = float(np.logical_and(pred_crop, target_crop).sum())
    pred_sum = float(pred_crop.sum())
    target_sum = float(target_crop.sum())
    union = float(np.logical_or(pred_crop, target_crop).sum())

    precision = intersection / max(pred_sum, 1.0)
    recall = intersection / max(target_sum, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    iou = intersection / max(union, 1.0)

    ssim_score = float(
        structural_similarity(
            (~target_crop).astype(np.uint8) * 255,
            (~pred_crop).astype(np.uint8) * 255,
            data_range=255,
        )
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "ssim_trace_crop": ssim_score,
    }


def _save_preview(panel_dir: Path, target: np.ndarray, rendered: np.ndarray, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(target, cmap="gray_r")
    axes[0].set_title("Target Binarized")
    axes[1].imshow(rendered, cmap="gray_r")
    axes[1].set_title("Rendered From CSV")
    overlap = np.zeros((*target.shape, 3), dtype=np.uint8)
    overlap[np.logical_and(target, rendered)] = [0, 0, 0]
    overlap[np.logical_and(target, ~rendered)] = [255, 0, 0]
    overlap[np.logical_and(~target, rendered)] = [0, 102, 255]
    axes[2].imshow(overlap)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(panel_dir.as_posix())
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_rendered_mask(rendered: np.ndarray, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    image = Image.fromarray((~rendered).astype(np.uint8) * 255)
    image.save(output_path)


def reconstruct_panel(
    panel_dir: str | Path,
    line_widths: list[int] | None = None,
    x_left_deltas: list[int] | None = None,
    x_right_deltas: list[int] | None = None,
    amplitude_scale_multipliers: list[float] | None = None,
    y_offset_deltas: list[float] | None = None,
    preview_output_path: str | Path | None = None,
) -> tuple[ReconstructionResult, np.ndarray]:
    line_widths = line_widths or [1, 2, 3, 4]
    x_left_deltas = x_left_deltas or [-8, 0, 8]
    x_right_deltas = x_right_deltas or [-12, 0, 12]
    amplitude_scale_multipliers = amplitude_scale_multipliers or [0.9, 1.0, 1.1]
    y_offset_deltas = y_offset_deltas or [-4.0, 0.0, 4.0]

    df, metadata, target = _load_panel(panel_dir)
    panel_path = Path(panel_dir)
    metadata_expected_traces = int(metadata["num_canales"])
    digitized_traces = int(df["channel"].nunique())
    peaks = _detect_trace_peaks(target, metadata_expected_traces)
    x_left, x_right = _estimate_x_bounds(target, peaks)
    amplitude_scale, channel_summary = _fit_amplitude_scale(df, peaks)
    crop_rows, crop_cols = _trace_crop_bounds(target, peaks, x_left, x_right)

    best_result: ReconstructionResult | None = None
    best_rendered: np.ndarray | None = None
    best_score = -np.inf

    for line_width in line_widths:
        for x_left_delta in x_left_deltas:
            for x_right_delta in x_right_deltas:
                for amplitude_scale_multiplier in amplitude_scale_multipliers:
                    for y_offset_delta in y_offset_deltas:
                        rendered = _render_from_mapping(
                            df=df,
                            canvas_shape=target.shape,
                            x_left=x_left + x_left_delta,
                            x_right=x_right + x_right_delta,
                            channel_summary=channel_summary,
                            amplitude_scale=amplitude_scale * amplitude_scale_multiplier,
                            line_width=line_width,
                            y_offset_delta=float(y_offset_delta),
                        )
                        scores = _score_binary(rendered, target, crop_rows, crop_cols)
                        score = scores["ssim_trace_crop"] + scores["iou"]

                        if score > best_score:
                            best_score = score
                            best_rendered = rendered
                            best_result = ReconstructionResult(
                                panel_dir=str(panel_path.resolve()),
                                panel_id=f"{panel_path.parent.name}/{panel_path.name}",
                                metadata_expected_traces=metadata_expected_traces,
                                digitized_traces=digitized_traces,
                                detected_trace_peaks=int(len(peaks)),
                                x_left=int(x_left + x_left_delta),
                                x_right=int(x_right + x_right_delta),
                                amplitude_scale=float(amplitude_scale * amplitude_scale_multiplier),
                                line_width=int(line_width),
                                amplitude_scale_multiplier=float(amplitude_scale_multiplier),
                                y_offset_delta=float(y_offset_delta),
                                precision=float(scores["precision"]),
                                recall=float(scores["recall"]),
                                f1=float(scores["f1"]),
                                iou=float(scores["iou"]),
                                ssim_trace_crop=float(scores["ssim_trace_crop"]),
                            )

    assert best_result is not None
    assert best_rendered is not None

    if preview_output_path is not None:
        _save_preview(panel_path, target, best_rendered, Path(preview_output_path))

    return best_result, best_rendered


def score_csv_against_binarized(
    csv_path: str | Path,
    binarized_image_path: str | Path,
    metadata_path: str | Path | None = None,
    panel_id: str | None = None,
    line_widths: list[int] | None = None,
    x_left_deltas: list[int] | None = None,
    x_right_deltas: list[int] | None = None,
    amplitude_scale_multipliers: list[float] | None = None,
    y_offset_deltas: list[float] | None = None,
    preview_output_path: str | Path | None = None,
) -> tuple[ReconstructionResult, np.ndarray]:
    line_widths = line_widths or [1, 2, 3, 4]
    x_left_deltas = x_left_deltas or [-8, 0, 8]
    x_right_deltas = x_right_deltas or [-12, 0, 12]
    amplitude_scale_multipliers = amplitude_scale_multipliers or [0.9, 1.0, 1.1]
    y_offset_deltas = y_offset_deltas or [-4.0, 0.0, 4.0]

    csv_path = Path(csv_path)
    binarized_image_path = Path(binarized_image_path)
    df, metadata, target = _load_inputs(
        csv_path=csv_path,
        binarized_image_path=binarized_image_path,
        metadata_path=metadata_path,
    )
    resolved_panel_id = panel_id or csv_path.stem
    resolved_panel_dir = str(csv_path.resolve().parent)

    metadata_expected_traces = int(metadata["num_canales"])
    digitized_traces = int(df["channel"].nunique())
    peaks = _detect_trace_peaks(target, metadata_expected_traces)
    x_left, x_right = _estimate_x_bounds(target, peaks)
    amplitude_scale, channel_summary = _fit_amplitude_scale(df, peaks)
    crop_rows, crop_cols = _trace_crop_bounds(target, peaks, x_left, x_right)

    best_result: ReconstructionResult | None = None
    best_rendered: np.ndarray | None = None
    best_score = -np.inf

    for line_width in line_widths:
        for x_left_delta in x_left_deltas:
            for x_right_delta in x_right_deltas:
                for amplitude_scale_multiplier in amplitude_scale_multipliers:
                    for y_offset_delta in y_offset_deltas:
                        rendered = _render_from_mapping(
                            df=df,
                            canvas_shape=target.shape,
                            x_left=x_left + x_left_delta,
                            x_right=x_right + x_right_delta,
                            channel_summary=channel_summary,
                            amplitude_scale=amplitude_scale * amplitude_scale_multiplier,
                            line_width=line_width,
                            y_offset_delta=float(y_offset_delta),
                        )
                        scores = _score_binary(rendered, target, crop_rows, crop_cols)
                        score = scores["ssim_trace_crop"] + scores["iou"]

                        if score > best_score:
                            best_score = score
                            best_rendered = rendered
                            best_result = ReconstructionResult(
                                panel_dir=resolved_panel_dir,
                                panel_id=resolved_panel_id,
                                metadata_expected_traces=metadata_expected_traces,
                                digitized_traces=digitized_traces,
                                detected_trace_peaks=int(len(peaks)),
                                x_left=int(x_left + x_left_delta),
                                x_right=int(x_right + x_right_delta),
                                amplitude_scale=float(amplitude_scale * amplitude_scale_multiplier),
                                line_width=int(line_width),
                                amplitude_scale_multiplier=float(amplitude_scale_multiplier),
                                y_offset_delta=float(y_offset_delta),
                                precision=float(scores["precision"]),
                                recall=float(scores["recall"]),
                                f1=float(scores["f1"]),
                                iou=float(scores["iou"]),
                                ssim_trace_crop=float(scores["ssim_trace_crop"]),
                            )

    assert best_result is not None
    assert best_rendered is not None

    if preview_output_path is not None:
        _save_preview(csv_path.parent, target, best_rendered, Path(preview_output_path))

    return best_result, best_rendered


def _iter_panel_dirs(data_dir: str | Path) -> list[Path]:
    base = Path(data_dir)
    return sorted(
        panel
        for fig_dir in base.glob("Fig_*")
        if fig_dir.is_dir()
        for panel in fig_dir.iterdir()
        if panel.is_dir()
    )


def smoke_test_reconstruction(
    data_dir: str | Path,
    output_dir: str | Path,
    max_panels: int | None = None,
    save_previews: bool = True,
    preview_count: int = 8,
    line_widths: list[int] | None = None,
    x_left_deltas: list[int] | None = None,
    x_right_deltas: list[int] | None = None,
    amplitude_scale_multipliers: list[float] | None = None,
    y_offset_deltas: list[float] | None = None,
) -> pd.DataFrame:
    output_path = ensure_dir(output_dir)
    preview_dir = ensure_dir(output_path / "previews")
    panel_dirs = _iter_panel_dirs(data_dir)
    if max_panels is not None:
        panel_dirs = panel_dirs[:max_panels]

    rows: list[dict[str, float | int | str]] = []
    for index, panel_dir in enumerate(panel_dirs):
        preview_path = preview_dir / f"{panel_dir.parent.name}_{panel_dir.name}.png" if save_previews and index < preview_count else None
        result, _ = reconstruct_panel(
            panel_dir=panel_dir,
            line_widths=line_widths,
            x_left_deltas=x_left_deltas,
            x_right_deltas=x_right_deltas,
            amplitude_scale_multipliers=amplitude_scale_multipliers,
            y_offset_deltas=y_offset_deltas,
            preview_output_path=preview_path,
        )
        rows.append(result.to_dict())

    results_df = pd.DataFrame(rows).sort_values("panel_id").reset_index(drop=True)
    results_df.to_csv(output_path / "reconstruction_metrics.csv", index=False)

    summary = {
        "panel_count": int(len(results_df)),
        "mean_ssim_trace_crop": float(results_df["ssim_trace_crop"].mean()),
        "median_ssim_trace_crop": float(results_df["ssim_trace_crop"].median()),
        "mean_iou": float(results_df["iou"].mean()),
        "median_iou": float(results_df["iou"].median()),
        "mean_f1": float(results_df["f1"].mean()),
    }
    pd.Series(summary).to_json(output_path / "summary.json", indent=2)
    return results_df


def screen_reconstruction_dataset(
    data_dir: str | Path,
    output_dir: str | Path,
    max_panels: int | None = None,
    line_widths: list[int] | None = None,
    x_left_deltas: list[int] | None = None,
    x_right_deltas: list[int] | None = None,
    amplitude_scale_multipliers: list[float] | None = None,
    y_offset_deltas: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = ensure_dir(output_dir)
    renders_dir = ensure_dir(output_path / "renders")
    previews_dir = ensure_dir(output_path / "previews")

    panel_dirs = _iter_panel_dirs(data_dir)
    if max_panels is not None:
        panel_dirs = panel_dirs[:max_panels]
    panel_rows: list[dict[str, float | int | str]] = []

    for panel_dir in panel_dirs:
        fig_name = panel_dir.parent.name
        panel_name = panel_dir.name
        preview_path = previews_dir / fig_name / f"{panel_name}_preview.png"
        render_path = renders_dir / fig_name / f"{panel_name}_rendered.png"

        result, rendered = reconstruct_panel(
            panel_dir=panel_dir,
            line_widths=line_widths,
            x_left_deltas=x_left_deltas,
            x_right_deltas=x_right_deltas,
            amplitude_scale_multipliers=amplitude_scale_multipliers,
            y_offset_deltas=y_offset_deltas,
            preview_output_path=preview_path,
        )
        _save_rendered_mask(rendered, render_path)

        row = result.to_dict()
        row["fig_name"] = fig_name
        row["panel_name"] = panel_name
        row["rendered_image_path"] = str(render_path.resolve())
        row["preview_image_path"] = str(preview_path.resolve())
        row["digitization_complete"] = bool(
            row["digitized_traces"] == row["metadata_expected_traces"]
        )
        panel_rows.append(row)

    panel_results = pd.DataFrame(panel_rows).sort_values(["fig_name", "panel_name"]).reset_index(drop=True)
    panel_results.to_csv(output_path / "panel_metrics.csv", index=False)

    figure_results = (
        panel_results.groupby("fig_name", dropna=False)
        .agg(
            panel_count=("panel_id", "size"),
            complete_digitization_panels=("digitization_complete", "sum"),
            mean_ssim_trace_crop=("ssim_trace_crop", "mean"),
            median_ssim_trace_crop=("ssim_trace_crop", "median"),
            min_ssim_trace_crop=("ssim_trace_crop", "min"),
            mean_iou=("iou", "mean"),
            median_iou=("iou", "median"),
            min_iou=("iou", "min"),
            mean_f1=("f1", "mean"),
            median_f1=("f1", "median"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
        )
        .reset_index()
    )
    figure_results["complete_digitization_fraction"] = (
        figure_results["complete_digitization_panels"] / figure_results["panel_count"]
    )
    figure_results = figure_results.sort_values("fig_name").reset_index(drop=True)
    figure_results.to_csv(output_path / "figure_report.csv", index=False)

    overall_summary = {
        "panel_count": int(len(panel_results)),
        "figure_count": int(figure_results["fig_name"].nunique()),
        "mean_ssim_trace_crop": float(panel_results["ssim_trace_crop"].mean()),
        "median_ssim_trace_crop": float(panel_results["ssim_trace_crop"].median()),
        "mean_iou": float(panel_results["iou"].mean()),
        "median_iou": float(panel_results["iou"].median()),
        "mean_f1": float(panel_results["f1"].mean()),
        "complete_digitization_fraction": float(panel_results["digitization_complete"].mean()),
    }
    with (output_path / "overall_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(overall_summary, handle, indent=2)

    figure_json = {
        row["fig_name"]: {
            key: (float(value) if isinstance(value, (np.floating, float)) else int(value) if isinstance(value, (np.integer, int)) else value)
            for key, value in row.items()
            if key != "fig_name"
        }
        for row in figure_results.to_dict(orient="records")
    }
    with (output_path / "figure_report.json").open("w", encoding="utf-8") as handle:
        json.dump(figure_json, handle, indent=2)

    return panel_results, figure_results
