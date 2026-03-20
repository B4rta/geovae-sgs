#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Documentation template of the anonymization workflow used to prepare the public
data release.

This script documents the release logic applied to CPT data:
1) applying a global coordinate shift, and
2) adding a very small stochastic perturbation to ln(qc).

Expected folder layout:
    meta_Projekt.csv
    csv/
    txt/

Public repository note:
The exact private-to-public transformation parameters are intentionally not
distributed in this repository. Accordingly, this file is provided as a
structural reference to the anonymization workflow rather than as a fully
executable reproduction tool for the original private dataset transformation.

The released files in Sample_data/ already represent the finalized public
version used for sharing and reproducibility.

If completed with internal parameters, the workflow creates a new sibling folder
instead of overwriting the originals. Only the data files are modified by
default. The trained_model folder is skipped because it may contain outputs or
metadata that would not remain self-consistent after anonymization and may still
retain original coordinate information.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# =========================
# USER SETTINGS
# =========================
# Intentionally omitted from the public repository.
# These values must be supplied internally for private-to-public export generation.
SHIFT_X = None          # global X shift
SHIFT_Y = None          # global Y shift
SHIFT_Z = 0.0           # set e.g. 50.0 if you also want to shift elevation values

# Very small perturbation in ln(qc) space.
# 0.003 means roughly 0.3% multiplicative noise on qc.
LN_QC_NOISE_STD = 0.003

# Reproducibility seed for deterministic noise generation.
SEED = 20260320

# Output naming
OUTPUT_SUFFIX = "_public_release"
MAKE_ZIP = True
COPY_TRAINED_MODEL_UNCHANGED = False

# TXT formatting
TXT_Z_DECIMALS = 2
TXT_QC_DECIMALS = 2
TXT_LN_QC_DECIMALS = 2
TXT_LAYER_DECIMALS = 1

# CSV formatting
CSV_FLOAT_DECIMALS = 12

# =========================
# INTERNAL HELPERS
# =========================
COORD_COLUMNS_META_Z = {"z", "z_bot", "z_1to2", "z_2to3", "z_3to4", "z_4to5"}


def fmt_float(value: float, decimals: int = CSV_FLOAT_DECIMALS) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
        if text == "-0":
            text = "0"
        return text
    return str(value)


def parse_float(value: str) -> float:
    s = str(value).strip()
    if s.lower() == "inf":
        return float("inf")
    if s.lower() == "-inf":
        return float("-inf")
    if s.lower() == "nan":
        return float("nan")
    return float(s)


def is_finite_number(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def deterministic_gaussian(key: str, std: float) -> float:
    """Stable Gaussian noise based on SHA256 + Box-Muller."""
    if std == 0:
        return 0.0

    digest = hashlib.sha256(f"{SEED}|{key}".encode("utf-8")).digest()
    a = int.from_bytes(digest[:8], "big")
    b = int.from_bytes(digest[8:16], "big")

    # convert to (0,1)
    u1 = ((a % (10**15)) + 0.5) / (10**15 + 1.0)
    u2 = ((b % (10**15)) + 0.5) / (10**15 + 1.0)

    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return std * z


def locate_dataset_root(start_dir: Path) -> Path:
    if (start_dir / "meta_Projekt.csv").exists() and (start_dir / "csv").is_dir() and (start_dir / "txt").is_dir():
        return start_dir

    candidates = []
    for p in [start_dir] + [x for x in start_dir.iterdir() if x.is_dir()]:
        if (p / "meta_Projekt.csv").exists() and (p / "csv").is_dir() and (p / "txt").is_dir():
            candidates.append(p)

    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        "Nem találom a dataset gyökerét. A scriptet tedd abba a mappába, ahol a "
        "meta_Projekt.csv, a csv/ és a txt/ mappa is megtalálható."
    )


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def shift_meta_row(row: Dict[str, str]) -> Dict[str, str]:
    out = dict(row)
    if "x" in out:
        out["x"] = fmt_float(parse_float(out["x"]) + SHIFT_X)
    if "y" in out:
        out["y"] = fmt_float(parse_float(out["y"]) + SHIFT_Y)
    if SHIFT_Z != 0.0:
        for col in COORD_COLUMNS_META_Z:
            if col in out and out[col] != "":
                try:
                    zval = parse_float(out[col])
                    if math.isfinite(zval):
                        out[col] = fmt_float(zval + SHIFT_Z)
                except Exception:
                    pass
    return out


def update_meta_csv(src: Path, dst: Path) -> int:
    with src.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [shift_meta_row(r) for r in reader]
        fieldnames = reader.fieldnames

    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def recalc_cusum(ln_qc_values: List[float]) -> List[float]:
    finite_vals = [v for v in ln_qc_values if is_finite_number(v)]
    if not finite_vals:
        return [float("nan")] * len(ln_qc_values)
    mean_val = sum(finite_vals) / len(finite_vals)
    out = []
    running = 0.0
    for v in ln_qc_values:
        if is_finite_number(v):
            running += (v - mean_val)
            out.append(running)
        else:
            out.append(float("nan"))
    return out


def process_profile_csv(src: Path, dst: Path) -> Tuple[int, int]:
    with src.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    ln_qc_new_values: List[float] = []

    for row in rows:
        # Optional vertical shift
        if SHIFT_Z != 0.0 and "z" in row and row["z"] != "":
            z_old = parse_float(row["z"])
            row["z"] = fmt_float(z_old + SHIFT_Z)
        else:
            z_old = parse_float(row["z"]) if "z" in row and row["z"] != "" else float("nan")

        # Minimal perturbation in ln(qc) space
        if "ln(qc)" in row and row["ln(qc)"] != "":
            ln_qc_old = parse_float(row["ln(qc)"])
        elif "qc" in row and row["qc"] != "":
            qc_old = max(parse_float(row["qc"]), 1e-12)
            ln_qc_old = math.log(qc_old)
        else:
            ln_qc_old = float("nan")

        key = f"{src.stem}|z={z_old:.6f}|ln_qc"
        noise = deterministic_gaussian(key, LN_QC_NOISE_STD)
        ln_qc_new = ln_qc_old + noise if is_finite_number(ln_qc_old) else ln_qc_old
        ln_qc_new_values.append(ln_qc_new)

        if is_finite_number(ln_qc_new):
            qc_new = math.exp(ln_qc_new)
            if "qc" in row:
                row["qc"] = fmt_float(qc_new)
            if "ln(qc)" in row:
                row["ln(qc)"] = fmt_float(ln_qc_new)

    # Recompute ln(qc)_cusum from the anonymized ln(qc)
    if rows and "ln(qc)_cusum" in rows[0]:
        cusum_vals = recalc_cusum(ln_qc_new_values)
        for row, cs in zip(rows, cusum_vals):
            row["ln(qc)_cusum"] = fmt_float(cs)

    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows), 1


def process_profile_txt(src: Path, dst: Path, paired_csv: Path | None = None) -> Tuple[int, int]:
    lines = src.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Túl rövid TXT fájl: {src.name}")

    header = lines[:4]
    data_lines = lines[4:]

    # Header coordinate shift
    new_header = []
    for line in header:
        if line.startswith("# X Coordinate:"):
            x_old = float(line.split(":", 1)[1].strip())
            line = f"# X Coordinate: {x_old + SHIFT_X}"
        elif line.startswith("# Y Coordinate:"):
            y_old = float(line.split(":", 1)[1].strip())
            line = f"# Y Coordinate: {y_old + SHIFT_Y}"
        new_header.append(line)

    out_data_lines: List[str] = []
    n_rows = 0

    paired_rows: List[Dict[str, str]] | None = None
    if paired_csv is not None and paired_csv.exists():
        with paired_csv.open("r", encoding="utf-8-sig", newline="") as f_csv:
            paired_rows = list(csv.DictReader(f_csv))

    for idx, raw in enumerate(data_lines):
        if not raw.strip():
            out_data_lines.append(raw)
            continue

        parts = raw.split()
        if len(parts) < 4:
            out_data_lines.append(raw)
            continue

        if paired_rows is not None and idx < len(paired_rows):
            prow = paired_rows[idx]
            z_new = float(prow["z"]) if "z" in prow else float(parts[0]) + SHIFT_Z
            qc_new = float(prow["qc"]) if "qc" in prow else float(parts[1])
            ln_qc_new = float(prow["ln(qc)"]) if "ln(qc)" in prow else math.log(max(qc_new, 1e-12))
            layer = float(prow["ID"]) if "ID" in prow else float(parts[3])
        else:
            z_old = float(parts[0])
            layer = float(parts[3])
            key = f"{src.stem}|z={z_old:.6f}|ln_qc"
            ln_qc_old = float(parts[2])
            ln_qc_new = ln_qc_old + deterministic_gaussian(key, LN_QC_NOISE_STD)
            qc_new = math.exp(ln_qc_new)
            z_new = z_old + SHIFT_Z

        line = (
            f"{z_new:.{TXT_Z_DECIMALS}f}\t"
            f"{qc_new:.{TXT_QC_DECIMALS}f}\t"
            f"{ln_qc_new:.{TXT_LN_QC_DECIMALS}f}\t"
            f"{layer:.{TXT_LAYER_DECIMALS}f}"
        )
        out_data_lines.append(line)
        n_rows += 1

    dst.write_text("\n".join(new_header + out_data_lines) + "\n", encoding="utf-8")
    return n_rows, 1


def write_manifest(dst_root: Path, dataset_root: Path, counts: Dict[str, int]) -> None:
    manifest = {
        "source_dataset_root": str(dataset_root),
        "output_dataset_root": str(dst_root),
        "shift": {"x": SHIFT_X, "y": SHIFT_Y, "z": SHIFT_Z},
        "ln_qc_noise_std": LN_QC_NOISE_STD,
        "seed": SEED,
        "copy_trained_model_unchanged": COPY_TRAINED_MODEL_UNCHANGED,
        "notes": [
            "A perturbáció determinisztikus és reprodukálható a seed miatt.",
            "A trained_model mappa alapból ki van hagyva, mert abban koordinátát tartalmazó derivált/modellezett fájlok is vannak.",
            "A script nem írja felül az eredeti adatokat.",
        ],
        "file_counts": counts,
    }
    (dst_root / "anonymization_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def maybe_copy_trained_model(src_root: Path, dst_root: Path) -> None:
    src_tm = src_root / "csv" / "trained_model"
    dst_tm = dst_root / "csv" / "trained_model"
    if COPY_TRAINED_MODEL_UNCHANGED and src_tm.exists():
        shutil.copytree(src_tm, dst_tm)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    dataset_root = locate_dataset_root(script_dir)
    output_root = dataset_root.parent / f"{dataset_root.name}{OUTPUT_SUFFIX}"

    ensure_clean_dir(output_root)
    (output_root / "csv").mkdir(parents=True, exist_ok=True)
    (output_root / "txt").mkdir(parents=True, exist_ok=True)

    counts = {
        "meta_rows": 0,
        "csv_profiles": 0,
        "csv_rows": 0,
        "txt_profiles": 0,
        "txt_rows": 0,
    }

    # Meta in root
    counts["meta_rows"] += update_meta_csv(
        dataset_root / "meta_Projekt.csv",
        output_root / "meta_Projekt.csv",
    )

    # Duplicate meta in csv/
    src_csv_meta = dataset_root / "csv" / "meta_Projekt.csv"
    if src_csv_meta.exists():
        update_meta_csv(src_csv_meta, output_root / "csv" / "meta_Projekt.csv")

    # CSV profiles (skip trained_model and meta duplicate)
    for src_csv in sorted((dataset_root / "csv").glob("*.csv")):
        if src_csv.name == "meta_Projekt.csv":
            continue
        rows, profiles = process_profile_csv(src_csv, output_root / "csv" / src_csv.name)
        counts["csv_rows"] += rows
        counts["csv_profiles"] += profiles

    # TXT profiles
    for src_txt in sorted((dataset_root / "txt").glob("*.txt")):
        paired_csv = output_root / "csv" / f"{src_txt.stem}.csv"
        rows, profiles = process_profile_txt(src_txt, output_root / "txt" / src_txt.name, paired_csv=paired_csv)
        counts["txt_rows"] += rows
        counts["txt_profiles"] += profiles

    maybe_copy_trained_model(dataset_root, output_root)
    write_manifest(output_root, dataset_root, counts)

    if MAKE_ZIP:
        zip_base = output_root.parent / output_root.name
        shutil.make_archive(str(zip_base), "zip", root_dir=output_root.parent, base_dir=output_root.name)

    print("Kész.")
    print(f"Forrás:  {dataset_root}")
    print(f"Kimenet: {output_root}")
    if MAKE_ZIP:
        print(f"ZIP:     {output_root}.zip")
    print(json.dumps(counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
