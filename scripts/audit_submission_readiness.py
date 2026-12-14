"""Record what data, optional dependencies, and real experiment runs exist locally."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/tables/submission_readiness.json"))
    args = parser.parse_args()

    raw = Path("data/raw")
    files = sorted(str(path) for path in raw.rglob("*") if path.is_file() and path.name != ".gitkeep")
    expected = {
        "retailrocket_events_csv": any(Path(path).name == "events.csv" for path in files),
        "movielens_1m_ratings": any(Path(path).name == "ratings.dat" for path in files),
    }
    run_path = Path("results/tables/assignment_experiments.json")
    runs = json.loads(run_path.read_text(encoding="utf-8")).get("runs", []) if run_path.exists() else []
    by_dataset_model = Counter((row.get("dataset", "unknown"), row.get("model", "unknown")) for row in runs)
    observed = [row for row in runs if row.get("data_provenance") == "local_dataset"]
    report = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "memory_total_bytes": _physical_memory_bytes(),
            "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        },
        "raw_data_files": files,
        "required_dataset_files_present": expected,
        "available_modules": {
            name: importlib.util.find_spec(name) is not None
            for name in ("numpy", "pandas", "torch", "pyspark", "hnswlib", "scipy", "sklearn", "matplotlib", "yaml", "kagglehub")
        },
        "kagglehub_credentials_available": _kagglehub_credentials_available(),
        "assignment_runner": {
            "run_count": len(runs),
            "observed_run_count": len(observed),
            "run_counts_by_dataset_and_model": {
                f"{dataset}/{model}": count for (dataset, model), count in sorted(by_dataset_model.items())
            },
        },
        "interpretation": "This is an environment and provenance audit, not an experiment result.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _physical_memory_bytes() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None


def _kagglehub_credentials_available() -> bool:
    try:
        from kagglehub.auth import get_kaggle_credentials
        get_kaggle_credentials()
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
