#!/usr/bin/env python3
"""Compare saved benchmark summaries that were scored on one manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_summary(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    config = value.get("config") or {}
    manifest_hash = config.get("manifest_sha256")
    if not manifest_hash:
        raise ValueError(f"{path} has no manifest_sha256 in its config")
    return {
        "file": path,
        "model": config.get("model") or path.stem,
        "manifest_sha256": manifest_hash,
        "expected": value.get("expected_samples"),
        "scored": value.get("samples_scored"),
        "cer": value.get("cer"),
        "wer": value.get("wer"),
        "seconds": value.get("mean_seconds_per_page"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Folder with earlier summary JSON files")
    parser.add_argument("new_run_dir", type=Path, help="New benchmark run folder with summary.json")
    args = parser.parse_args()

    new = load_summary(args.new_run_dir / "summary.json")
    earlier = []
    for path in sorted(args.experiment_dir.glob("*.json")):
        old = load_summary(path)
        if old["manifest_sha256"] == new["manifest_sha256"]:
            earlier.append(old)
    if not earlier:
        raise SystemExit("No earlier summaries use the same manifest hash as the new run")

    rows = earlier + [new]
    expected_counts = {row["expected"] for row in rows}
    if len(expected_counts) != 1:
        raise SystemExit(f"Expected sample counts differ for a shared manifest: {sorted(expected_counts)}")

    print(f"Manifest SHA256: {new['manifest_sha256']}")
    print(f"Same manifest: {new['expected']} expected pages")
    print(f"{'Model':<34} {'CER':>9} {'WER':>9} {'sec/page':>10} {'scored':>10}")
    for row in rows:
        cer = "—" if row["cer"] is None else f"{row['cer']:.2%}"
        wer = "—" if row["wer"] is None else f"{row['wer']:.2%}"
        seconds = "—" if row["seconds"] is None else f"{row['seconds']:.2f}"
        print(f"{row['model']:<34.34} {cer:>9} {wer:>9} {seconds:>10} "
              f"{row['scored']}/{row['expected']: <7}")


if __name__ == "__main__":
    main()
