import shutil
from pathlib import Path

from diffusion_model_score.evaluation import (
    reconstruct_panel,
    score_csv_against_binarized,
    screen_reconstruction_dataset,
)


def test_single_panel_reconstruction_runs() -> None:
    panel_dir = Path("data/Fig_14/Fig_14.1")
    result, rendered = reconstruct_panel(panel_dir)
    assert rendered.ndim == 2
    assert result.detected_trace_peaks == result.metadata_expected_traces
    assert result.digitized_traces == result.metadata_expected_traces
    assert result.iou > 0.6


def test_file_based_scoring_api_matches_panel_loader() -> None:
    panel_dir = Path("data/Fig_14/Fig_14.1")
    panel_result, _ = reconstruct_panel(panel_dir)
    file_result, rendered = score_csv_against_binarized(
        csv_path=panel_dir / "fig_141.csv",
        binarized_image_path=panel_dir / "fig_141_binarizada.png",
        metadata_path=panel_dir / "fig_141.metadata.json",
        panel_id="Fig_14/Fig_14.1",
    )
    assert rendered.ndim == 2
    assert file_result.panel_id == panel_result.panel_id
    assert abs(file_result.ssim_trace_crop - panel_result.ssim_trace_crop) < 1e-9
    assert abs(file_result.iou - panel_result.iou) < 1e-9


def test_screening_writes_reports() -> None:
    output_dir = Path("outputs/test_screening_pytest")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    panel_results, figure_results = screen_reconstruction_dataset(
        data_dir="data",
        output_dir=output_dir,
        max_panels=1,
    )
    assert len(panel_results) == 1
    assert len(figure_results) == 1
    assert (output_dir / "panel_metrics.csv").exists()
    assert (output_dir / "figure_report.csv").exists()
    assert (output_dir / "figure_report.json").exists()
    assert (output_dir / "overall_summary.json").exists()
