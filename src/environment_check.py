import platform
import shutil
import sys
from importlib import metadata

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "streamlit",
    "plotly",
    "joblib",
    "pytest",
    "ruff",
]


def main() -> None:
    """Print Python, OS, disk, and installed package verification summary."""
    print("=== PowerPrint Environment Check ===")
    print(f"Python: {sys.version.split()[0]} ({platform.architecture()[0]})")
    print(f"Executable: {sys.executable}")
    print(f"OS: {platform.platform()}")

    usage = shutil.disk_usage("D:\\")
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    print(f"D: Drive Space: {free_gb:.2f} GB free / {total_gb:.2f} GB total")

    dist_map = {
        "sklearn": "scikit-learn",
    }
    missing = []
    for import_name in REQUIRED_PACKAGES:
        dist_name = dist_map.get(import_name, import_name)
        try:
            ver = metadata.version(dist_name)
            print(f"  [OK] {dist_name}=={ver}")
        except metadata.PackageNotFoundError:
            print(f"  [MISSING] {dist_name}")
            missing.append(dist_name)

    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}")
    print("Environment check PASSED.")


if __name__ == "__main__":
    main()