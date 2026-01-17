"""Utility: print nuPlan metrics summary from a simulation output folder.

nuPlan's simulation runner writes metric artifacts (JSON/CSV/Parquet) into the
experiment output directory. The exact filenames can differ between devkit
versions and configs.

This script tries to be robust:
- Recursively search for JSON files containing "metric" or "score".
- For each JSON found, try to extract a flat dict of scalars.

Usage:
  python -m pci_nuplan.scripts.print_metrics --exp_dir /path/to/nuplan/exp/<...>

If the script cannot find a recognizable metrics file, it will print the list
of candidate files so you can inspect them manually.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _flatten(d: Any, prefix: str = "") -> Dict[str, float]:
    """Flatten nested dict/list into {"a.b": scalar} where possible."""
    out: Dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            key = f"{prefix}[{i}]" if prefix else f"[{i}]"
            out.update(_flatten(v, key))
    else:
        if _is_scalar(d):
            out[prefix] = float(d)
    return out


def _find_candidate_json(exp_dir: Path) -> Iterable[Path]:
    keywords = ("metric", "score", "summary")
    for p in exp_dir.rglob("*.json"):
        name = p.name.lower()
        if any(k in name for k in keywords):
            yield p


def _try_load_json(p: Path) -> Tuple[bool, Dict[str, float]]:
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False, {}

    flat = _flatten(data)
    # Heuristic: keep only a reasonable number of scalars.
    if len(flat) < 3:
        return False, {}
    return True, flat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", type=str, required=True, help="nuPlan simulation experiment output directory")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    if not exp_dir.exists():
        raise FileNotFoundError(f"exp_dir not found: {exp_dir}")

    candidates = list(_find_candidate_json(exp_dir))
    if not candidates:
        print(f"No candidate metrics JSON found under: {exp_dir}")
        print("Tip: check the folder contents, nuPlan may have written Parquet/CSV instead.")
        return

    printed_any = False
    for p in sorted(candidates):
        ok, flat = _try_load_json(p)
        if not ok:
            continue
        printed_any = True
        print("=" * 80)
        print(f"Metrics file: {p}")
        # Print sorted metrics
        for k in sorted(flat.keys()):
            print(f"{k}: {flat[k]:.6f}")

    if not printed_any:
        print("Found JSON files but couldn't parse scalar metrics. Candidate files:")
        for p in sorted(candidates):
            print(f"- {p}")


if __name__ == "__main__":
    main()
