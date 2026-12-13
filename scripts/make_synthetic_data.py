"""Create a tiny deterministic clickstream for integration work, not evaluation claims."""
import json
from pathlib import Path


def main():
    path = Path("data/processed/synthetic_sessions.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for session in range(30):
            items = [session % 12, (session + 1) % 12, (session + 2) % 12, (session + 3) % 12]
            start = 1_700_000_000_000 + session * 3_600_000
            handle.write(json.dumps({"session_id": f"synthetic_{session}", "data_kind": "synthetic",
                                     "items": items,
                                     "timestamps": [start + index * 60_000 for index in range(4)]}) + "\n")
    print(f"Wrote deterministic synthetic fixture to {path}; these are not observed products or benchmark results.")


if __name__ == "__main__":
    main()
