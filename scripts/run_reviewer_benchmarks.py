#!/usr/bin/env python3
"""Generate reviewer-requested benchmark artifacts for the public repository.

This script deliberately uses a compact, classical SGS baseline. It does not
copy the advanced SGS implementation from the private test repository.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sgs_vae_gp import benchmarking as bench
from sgs_vae_gp import sgs_core as core
from sgs_vae_gp.settings import DATA_ROOT, META_CSV_NAME


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reviewer benchmark and figure generator")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--meta-csv", default=META_CSV_NAME)
    parser.add_argument("--rounds-csv", default="validations/validation_rounds.csv")
    parser.add_argument("--validation-dir", default="outputs/reviewer_validation/validation")
    parser.add_argument("--benchmark-dir", default="outputs/reviewer_benchmark")
    parser.add_argument("--reviewer-dir", default="outputs/reviewer_artifacts")
    parser.add_argument("--sgs-realizations", type=int, default=64)
    parser.add_argument("--sgs-neighbors", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sgs", action="store_true")
    parser.add_argument("--skip-artifacts", action="store_true")
    parser.add_argument("--run-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-epochs", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = _resolve(args.data_root)
    meta_path = _resolve(args.meta_csv)
    if not meta_path.exists():
        meta_path = data_root.parent / args.meta_csv
    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)

    outputs = {}
    if not args.skip_sgs:
        outputs["basic_sgs_ln_qc"] = bench.run_basic_sgs_benchmark(
            meta, interfaces, num_layers, cpt_map,
            rounds_csv=_resolve(args.rounds_csv),
            output_dir=_resolve(args.benchmark_dir),
            variable="ln_qc",
            n_realizations=args.sgs_realizations,
            num_neighbors=args.sgs_neighbors,
            seed=args.seed,
        )
        if any("fs" in df.columns for df in cpt_map.values()):
            outputs["basic_sgs_ln_fs"] = bench.run_basic_sgs_benchmark(
                meta, interfaces, num_layers, cpt_map,
                rounds_csv=_resolve(args.rounds_csv),
                output_dir=_resolve(args.benchmark_dir),
                variable="ln_fs",
                n_realizations=max(16, args.sgs_realizations // 2),
                num_neighbors=args.sgs_neighbors,
                seed=args.seed + 5000,
            )

    if args.run_sensitivity:
        outputs["sensitivity"] = bench.run_quick_sensitivity(
            meta, interfaces, num_layers, cpt_map,
            output_dir=_resolve(args.reviewer_dir),
            epochs_tune=args.sensitivity_epochs,
        )

    if not args.skip_artifacts:
        bench.write_review_artifacts(
            validation_dir=_resolve(args.validation_dir),
            benchmark_dir=_resolve(args.benchmark_dir),
            output_dir=_resolve(args.reviewer_dir),
        )
        outputs["reviewer_artifacts"] = str(_resolve(args.reviewer_dir))

    bench.write_run_manifest(_resolve(args.reviewer_dir) / "reviewer_benchmark_manifest.json", outputs)


if __name__ == "__main__":
    main()
