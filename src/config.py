from dataclasses import dataclass
from pathlib import Path


def get_project_root() -> Path:
    """Return the PowerPrint repository root directory."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized filesystem paths and default settings for PowerPrint."""

    root_dir: Path = get_project_root()
    dataset_dir: Path = root_dir / "dataset"
    raw_data_dir: Path = dataset_dir / "raw"
    processed_data_dir: Path = dataset_dir / "processed"
    sample_data_dir: Path = dataset_dir / "sample"
    saved_models_dir: Path = root_dir / "saved_models"
    evaluation_dir: Path = root_dir / "evaluation"
    reports_dir: Path = root_dir / "reports"
    random_seed: int = 42
    target_sampling_seconds: int = 8


CONFIG = ProjectConfig()