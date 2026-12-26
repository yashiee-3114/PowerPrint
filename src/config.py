from dataclasses import dataclass, field
from pathlib import Path


def get_project_root() -> Path:
    """Return the PowerPrint repository root directory."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized filesystem paths and default settings for PowerPrint."""

    root_dir: Path = field(default_factory=get_project_root)
    dataset_dir: Path = field(default_factory=lambda: get_project_root() / "dataset")
    raw_data_dir: Path = field(default_factory=lambda: get_project_root() / "dataset" / "raw")
    processed_data_dir: Path = field(
        default_factory=lambda: get_project_root() / "dataset" / "processed"
    )
    sample_data_dir: Path = field(default_factory=lambda: get_project_root() / "dataset" / "sample")
    saved_models_dir: Path = field(default_factory=lambda: get_project_root() / "saved_models")
    evaluation_dir: Path = field(default_factory=lambda: get_project_root() / "evaluation")
    reports_dir: Path = field(default_factory=lambda: get_project_root() / "reports")
    random_seed: int = 42
    target_sampling_seconds: int = 8


CONFIG = ProjectConfig()