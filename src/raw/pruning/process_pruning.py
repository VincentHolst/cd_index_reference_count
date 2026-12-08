#!/usr/bin/env python3
"""Build the processed pruning tables read by notebook 01 (Fig. 1C-D, Figs. S5-S7).

Reads the raw outputs of New_SciSciNet_pruning_cluster_v3.py and of the three
robustness variants, and writes the targeted, mean and robustness tables.
Each paper is compared at random with its level-0 or level-2 value: one seed-42
random sequence runs through all main files in order of their focal months, and
each robustness variant uses its own seed-42 sequence.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PREFIX = "SciSciNet_df_"
SUFFIX = "_pruning_month_1945_2017_levels2_maxreferences50"
FILENAMES = {
    "targeted": PREFIX + "targeted" + SUFFIX + "_v2_processed.csv",
    "mean": PREFIX + "mean" + SUFFIX + "_v2_processed.csv",
    "robustness": PREFIX + "targeted" + SUFFIX + "_robustness_v2_processed.csv",
}
VARIANTS = ("cd10", "cd20", "no_squishing", "di_5", "di_5_no_squishing")
LABELS = dict(zip(VARIANTS, ("cd_10", "cd_20", "di_nok", "di_5", "di_nok_5")))
ROBUSTNESS_YEARS = (1984, 2000)
ROBUSTNESS_INPUTS = {
    "cd10": "_ten_year_window_levels2_maxreferences50_v2.csv",
    "cd20": "_twenty_year_window_levels2_maxreferences50_v2.csv",
    "no_squishing": "_levels2_maxreferences50_no_squishing_v2.csv",
    "di_5": "_levels2_maxreferences50_di_5_v2.csv",
    "di_5_no_squishing": "_levels2_maxreferences50_di_5_no_squishing_v2.csv",
}


def require(condition, message):
    if not np.asarray(condition).all():
        raise ValueError(message)


def normalized(raw):
    return raw.rename(columns={"forward_citations_5": "forward_citations_t"})


def transform_main(raw, mask):
    """Targeted and mean rows for one chunk; mask picks level 2 (True) or level 0 per paper."""
    raw = normalized(raw).reset_index(drop=True)
    base = raw[["paper_id", "references", "forward_citations_t"]].copy()
    base.insert(1, "year", pd.to_datetime(raw.publication_date,
                format="%Y-%m-%d", errors="coerce").dt.year)
    base.rename(columns={"forward_citations_t": "forward_citations_5"}, inplace=True)
    targeted = base.copy()
    targeted["cd_5_base_level"] = raw.cd_5_level1
    targeted["cd_5_altered"] = np.where(mask, raw.cd_5_level2, raw.cd_5_level0)
    targeted["cd_5_level0"] = raw.cd_5_level0
    targeted["cd_5_level2"] = raw.cd_5_level2
    for name in ("N_F", "N_B", "N_R"):
        targeted[name + "_base_level"] = raw[name + "_level1"]
        targeted[name + "_altered"] = np.where(mask, raw[name + "_level2"], raw[name + "_level0"])
    mean = base.copy()
    mean["cd_5_base_level"] = np.where(mask, raw.cd_5_level1, raw.cd_5_mean_level1)
    mean["cd_5_altered"] = np.where(mask, raw.cd_5_mean_level2, raw.cd_5_level0)
    denominator = np.where(mask, raw.references - 1, raw.references)
    mean["cd_5_swap_sign_altered_fraction"] = np.where(
        mask, raw.cd_5_swap_sign_level2, raw.cd_5_swap_sign_level1) / denominator
    mean["cd_5_standard_deviation_altered"] = np.sqrt(np.where(
        mask, raw.cd_5_sum_squared_differences_level2,
        raw.cd_5_sum_squared_differences_level1) / denominator)
    return targeted, mean


def transform_robustness(raw, variant):
    label = LABELS[variant]
    require(raw.paper_id.is_unique, f"Duplicate IDs: {variant}")
    result = raw[["paper_id", "references"] if variant == "cd10" else ["paper_id"]].copy()
    mask = np.random.RandomState(42).choice([True, False], size=len(raw))
    result[label + "_base_level"] = raw.cd_5_level1
    result[label + "_altered"] = np.where(mask, raw.cd_5_level2, raw.cd_5_level0)
    return result


def merge_robustness(tables):
    result = tables["cd10"]
    joins = []
    for variant in VARIANTS[1:]:
        other = tables[variant]
        #The DI5 runs only cover papers with at least seven references; the other indicators keep theirs
        how = "left" if variant.startswith("di_5") else "inner"
        joined = result.merge(other, on="paper_id", how=how, sort=False, validate="one_to_one")
        joins.append({"variant": variant, "left_rows": len(result), "right_rows": len(other),
                      "output_rows": len(joined), "left_dropped": len(result) - len(joined),
                      "right_excluded": len(other) - len(joined)})
        result = joined
    return result, joins


def robustness_file(folder, variant, year):
    return folder / f"{PREFIX}targeted_pruning_month_{year}_01_{year}_12{ROBUSTNESS_INPUTS[variant]}"


def focal_start(path):
    match = re.search(r"_month_(\d{4})_(\d{2})_\d{4}_\d{2}_", path.name)
    require(match is not None, f"No focal months in the file name: {path.name}")
    return match.groups()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, nargs="+", required=True,
                        help="Raw main pruning CSVs; processed in order of their focal months.")
    parser.add_argument("--robustness-dir", type=Path, required=True,
                        help="Folder with the raw robustness CSVs for 1984 and 2000.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=100000)
    args = parser.parse_args(argv)

    main_files = sorted(args.main, key=focal_start)
    starts = [focal_start(path) for path in main_files]
    require(len(set(starts)) == len(starts), "Two main files start in the same month")
    outputs = {key: args.output_dir / name for key, name in FILENAMES.items()}
    for path in outputs.values():
        require(not path.exists(), f"Refusing to overwrite: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # One continuous seed-42 sequence, shared by the targeted and mean tables.
    rng = np.random.RandomState(42)
    total_rows = 0
    with outputs["targeted"].open("x") as tf, outputs["mean"].open("x") as mf:
        for path in main_files:
            for raw in pd.read_csv(path, chunksize=args.chunk_size):
                raw.reset_index(drop=True, inplace=True)
                mask = rng.choice([True, False], size=len(raw))
                for processed, handle in zip(transform_main(raw, mask), (tf, mf)):
                    processed.to_csv(handle, index=False, header=total_rows == 0)
                total_rows += len(raw)
            print(f"Processed {path.name}; {total_rows:,} rows so far", flush=True)

    tables = {}
    for variant in VARIANTS:
        parts = [pd.read_csv(robustness_file(args.robustness_dir, variant, year)) for year in ROBUSTNESS_YEARS]
        tables[variant] = transform_robustness(pd.concat(parts, ignore_index=True), variant)
    robust, joins = merge_robustness(tables)
    robust.to_csv(outputs["robustness"], index=False, mode="x")
    print(f"Wrote {total_rows:,} main rows and {len(robust):,} robustness rows to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
