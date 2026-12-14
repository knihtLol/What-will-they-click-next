"""Create a clean source/results archive without raw data or virtualenv files."""
from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [".gitignore", "README.md", "IMPLEMENTATION_STATUS.md", "IMPLEMENTATION_PLAN.md",
           "DEFENSE_GUIDE.md", "FINAL_REPORT.md",
           "FINAL_REPORT.pdf", "requirements.txt", "main.py", "download_retailrocket.py",
           "configs", "src", "scripts", "tests",
           "data/README.md", "data/processed/synthetic_sessions.jsonl", "results/tables",
           "results/plots", "results/logs"]


def allowed(path: Path, archive_path: str) -> bool:
    parts = Path(archive_path).parts
    if ".venv" in parts or ".git" in parts or "__pycache__" in parts or ".pytest_cache" in parts:
        return False
    if parts[:2] == ("data", "raw"):
        return False
    if path.suffix in {".pyc", ".pyo", ".tmp", ".pt", ".pth"}:
        return False
    if archive_path in {"results/logs/active_config.yaml", "results/logs/active_metrics.json"}:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Project5_submission.zip")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    files = []
    for relative in INCLUDE:
        source = ROOT / relative
        if source.is_file():
            files.append(source)
        elif source.is_dir():
            files.extend(path for path in source.rglob("*") if path.is_file())
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(files)):
            name = path.relative_to(ROOT).as_posix()
            if allowed(path, name):
                archive.write(path, name)
    temp.replace(output)
    print(f"Created {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
