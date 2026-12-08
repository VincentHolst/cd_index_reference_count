"""Extract review -> cited-paper IDs from the SciSciNet edge arrays.

Both endpoints must pass the Journal / field filter used for the CD index. No publication-date,
year, citation-count or reference-count filter is applied to the cited papers.
Output: one distinct (ReviewPaperID, CitedPaperID) pair per row, sorted by IDs.
The input CSV selects the reviews; its optional `references` column validates
raw edge counts before deduplication, matching the reference counts of the CD computation.
Optional --main-csv and --ranking-journal-ids add cited-paper CD10 percentiles
using the population and percentileofscore(kind='rank') rule of the preprocessing notebook
(notebooks/preprocessing/00_preprocessing_final.ipynb).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


EXCLUDED_FIELDS = ["Art", "History", "Philosophy", "Not defined"]
PAIR_COLUMNS = ["ReviewPaperID", "CitedPaperID"]
NETWORK_NAMES = ["SciSciNet_node_list.npy", "SciSciNet_DocType.npy",
                 "SciSciNet_Field_Name.npy", "SciSciNet_adjacency_matrix_rows.npy",
                 "SciSciNet_adjacency_matrix_cols.npy"]


def file_provenance(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def cd10_percentiles(reference, scores):
    """SciPy's default rank percentiles, using binary searches instead of broadcasting."""
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 1 or not len(reference) or not np.isfinite(reference).all():
        raise ValueError("CD10 ranking population must be nonempty and finite")
    reference = np.sort(reference)
    scores = np.asarray(scores, dtype=float)
    left = np.searchsorted(reference, scores, side="left")
    right = np.searchsorted(reference, scores, side="right")
    ranks = (left + right + (right > left)) * (50.0 / len(reference))
    return np.where(np.isfinite(scores), ranks, np.nan)


def add_cited_ranks(pairs, main_csv, journal_ids_path, check_csv=None, chunk_size=250_000):
    """Keep every pair; score distinct cited IDs against the pooled ranking population of the preprocessing notebook."""
    ranking_ids = np.load(journal_ids_path)
    if ranking_ids.ndim != 1 or ranking_ids.dtype.kind not in "iu":
        raise ValueError("Expected a one-dimensional integer ranking-ID array")
    cited_ids = pd.Index(pairs.CitedPaperID.unique())
    baseline_chunks, cited_chunks = [], []
    columns = ["PaperID", "year", "references_before", "forward_citations_5", "cd_10"]
    rows_read = 0
    with pd.read_csv(main_csv, usecols=columns, chunksize=chunk_size,
                     dtype={"PaperID": "int64"}) as reader:
        for chunk in reader:
            eligible = (chunk.year.between(1945, 2012)
                        & chunk.references_before.gt(0)
                        & chunk.forward_citations_5.gt(0)
                        & chunk.PaperID.isin(ranking_ids))
            baseline_chunks.append(chunk.loc[eligible, "cd_10"].to_numpy())
            cited_chunks.append(chunk.loc[chunk.PaperID.isin(cited_ids), ["PaperID", "cd_10"]])
            rows_read += len(chunk)
            if rows_read % (10 * chunk_size) == 0:
                print(f"Read {rows_read:,} main-table rows for CD10 ranks", flush=True)
    baseline = np.concatenate(baseline_chunks) if baseline_chunks else np.array([])
    values = (pd.concat(cited_chunks, ignore_index=True) if cited_chunks
              else pd.DataFrame({"PaperID": pd.Series(dtype="int64"),
                                 "cd_10": pd.Series(dtype=float)}))
    if not values.PaperID.is_unique:
        raise ValueError("Duplicate cited PaperIDs in the main table")
    values = values.rename(columns={"PaperID": "CitedPaperID", "cd_10": "cited_cd_10"})
    cited = pd.DataFrame({"CitedPaperID": cited_ids}).merge(
        values, on="CitedPaperID", how="left", validate="one_to_one", indicator=True)
    cited["cited_cd_10_rank"] = cd10_percentiles(baseline, cited.cited_cd_10)
    cited["cited_rank_status"] = np.where(
        cited._merge.eq("left_only"), "not_in_main_table",
        np.where(np.isfinite(cited.cited_cd_10), "ranked", "missing_cd_10"))
    cited = cited.drop(columns="_merge")
    result = pairs.merge(cited, on="CitedPaperID", how="left", sort=False,
                         validate="many_to_one")
    if not result[PAIR_COLUMNS].equals(pairs[PAIR_COLUMNS]):
        raise ValueError("Ranking changed the reference pairs or their order")
    report = {
        "score": "cd_10", "rank_scale": "0–100; higher = higher CD10",
        "method": "scipy.stats.percentileofscore(kind='rank') via sorted binary searches",
        "baseline": "Nobel-associated journal IDs; 1945–2012 inclusive; references_before > 0; forward_citations_5 > 0; pooled across years/fields",
        "baseline_papers": len(baseline), "main_rows_read": rows_read,
        "undefined_scores": "Retained with NaN ranks; no zero imputation. Nonfinite baseline scores cause an error.",
        "distinct_cited_papers_by_status": {str(k): int(v) for k, v in cited.cited_rank_status.value_counts().items()},
        "pairs_by_status": {str(k): int(v) for k, v in result.cited_rank_status.value_counts().items()},
    }
    if check_csv is not None:
        check = pd.read_csv(check_csv, usecols=["PaperID", "cd_10", "cd_10_rank"],
                            dtype={"PaperID": "int64"})
        if check.empty or not check.PaperID.is_unique:
            raise ValueError("Expected unique, nonempty papers in the rank-check CSV")
        recomputed = cd10_percentiles(baseline, check.cd_10)
        # One percentile position of tolerance accommodates rounding from
        # score/rank CSV round trips without changing tie handling.
        tolerance = 100.0 / len(baseline)
        np.testing.assert_allclose(recomputed, check.cd_10_rank.to_numpy(),
                                   rtol=0, atol=tolerance, equal_nan=True)
        finite = np.isfinite(recomputed)
        report["existing_rank_check"] = {
            "papers": len(check), "passed": True, "absolute_tolerance": tolerance,
            "max_absolute_difference": float(np.max(np.abs(
                recomputed[finite] - check.cd_10_rank.to_numpy()[finite]))) if finite.any() else 0.0,
        }
    print(f"CD10 ranking population: {len(baseline):,}; cited-paper coverage: "
          f"{report['distinct_cited_papers_by_status']}", flush=True)
    return result, report


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing the five original network arrays")
    parser.add_argument("--reviews-csv", type=Path, required=True,
                        help="Review cohort with unique PaperID values")
    parser.add_argument("--output-csv", type=Path, required=True,
                        help="New pair CSV; a .csv.json provenance summary is also saved")
    parser.add_argument("--chunk-size", type=positive_int, default=5_000_000)
    parser.add_argument("--main-csv", type=Path,
                        help="Main analytical table; supply with --ranking-journal-ids")
    parser.add_argument("--ranking-journal-ids", type=Path,
                        help="SciSciNet_journal_of_nobel_PaperID_v3.npy")
    parser.add_argument("--rank-check-csv", type=Path,
                        help="Optional existing ranked review CSV to verify the ranking baseline")
    args = parser.parse_args(argv)
    if bool(args.main_csv) != bool(args.ranking_journal_ids):
        parser.error("--main-csv and --ranking-journal-ids must be supplied together")
    if args.rank_check_csv and not args.main_csv:
        parser.error("--rank-check-csv requires the ranking inputs")
    ranking_paths = {name: path.resolve() for name, path in [
        ("main_csv", args.main_csv), ("journal_ids", args.ranking_journal_ids),
        ("rank_check_csv", args.rank_check_csv)] if path is not None}
    input_dir = args.input_dir.resolve()
    review_path = args.reviews_csv.resolve()
    output = args.output_csv.resolve()
    metadata = output.with_suffix(output.suffix + ".json")
    temporary = output.with_suffix(output.suffix + ".tmp")
    network_paths = [input_dir / name for name in NETWORK_NAMES]
    if {output, metadata, temporary} & {review_path, *network_paths, *ranking_paths.values()}:
        raise ValueError("Output paths must not overwrite inputs")
    for path in [output, metadata, temporary]:
        if path.exists():
            raise FileExistsError(f"Preserving existing file: {path}")

    reviews = pd.read_csv(review_path, dtype={"PaperID": "int64"})
    if reviews.empty or not reviews.PaperID.is_unique:
        raise ValueError("Expected a nonempty review cohort with unique PaperIDs")
    review_ids = reviews.PaperID.to_numpy()
    provenance = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reviews_csv": str(review_path),
        "reviews_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "network": [{"path": str(p), "bytes": p.stat().st_size,
                     "mtime_ns": p.stat().st_mtime_ns} for p in network_paths],
        "filter": {"DocType": "Journal", "excluded_fields": EXCLUDED_FIELDS,
                   "publication_date_or_year_filter": None},
        "output_csv": str(output),
    }
    if ranking_paths:
        print("Recording ranking-input checksums", flush=True)
        provenance["ranking_inputs"] = {name: file_provenance(path)
                                        for name, path in ranking_paths.items()}

    papers = np.load(network_paths[0], mmap_mode="r")
    if papers.ndim != 1 or papers.dtype.kind not in "iu":
        raise ValueError("Expected a one-dimensional integer node-ID array")
    doctype = np.load(network_paths[1], allow_pickle=True)
    if doctype.shape != papers.shape:
        raise ValueError("Document types must share the node-list ordering/length")
    journal = doctype == "Journal"
    del doctype
    field = np.load(network_paths[2], allow_pickle=True)
    if field.shape != papers.shape:
        raise ValueError("Fields must share the node-list ordering/length")
    journal &= np.isin(field, EXCLUDED_FIELDS, invert=True)
    del field

    # Mark sources in chunks so membership lookup does not sort the whole graph.
    is_review = np.empty(len(papers), dtype=bool)
    for start in range(0, len(papers), args.chunk_size):
        stop = start + args.chunk_size
        is_review[start:stop] = np.isin(papers[start:stop], review_ids)
    found = papers[is_review]
    missing = np.setdiff1d(review_ids, found)
    if len(missing) or len(found) != len(review_ids):
        raise ValueError(f"Review IDs missing/duplicated in the network: {missing[:10].tolist()}")
    if not journal[is_review].all():
        raise ValueError("Some selected reviews fail the Journal / field filter")

    rows = np.load(network_paths[3], mmap_mode="r")
    cols = np.load(network_paths[4], mmap_mode="r")
    if (rows.ndim != 1 or rows.shape != cols.shape
            or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu"):
        raise ValueError("Expected equally sized one-dimensional integer edge arrays")
    print(f"Extracting references of {len(reviews):,} reviews; scanning {len(rows):,} edges",
          flush=True)
    pieces = []
    for start in range(0, len(rows), args.chunk_size):
        stop = min(start + args.chunk_size, len(rows))
        row, col = rows[start:stop], cols[start:stop]
        if min(row.min(), col.min()) < 0 or max(row.max(), col.max()) >= len(papers):
            raise ValueError(f"Edge indices outside the node list in chunk starting at {start}")
        # row cites col. All selected sources already passed the same filter.
        keep = is_review[row] & journal[col]
        if keep.any():
            pieces.append(np.column_stack((papers[row[keep]], papers[col[keep]])))
        print(f"Scanned {stop:,} / {len(rows):,} edges", flush=True)
    values = np.concatenate(pieces) if pieces else np.empty((0, 2), dtype=np.int64)
    pairs = pd.DataFrame(values, columns=PAIR_COLUMNS)
    del pieces, values
    raw_edges = len(pairs)
    counts = pairs.ReviewPaperID.value_counts().reindex(review_ids, fill_value=0)
    if "references" in reviews:
        expected = pd.to_numeric(reviews.references, errors="raise").to_numpy()
        mismatch = counts.to_numpy() != expected
        if mismatch.any():
            raise ValueError("Extracted counts differ from the cohort's references column for "
                             f"PaperIDs {review_ids[mismatch][:10].tolist()}")
        print("All per-review raw reference counts match the input CSV", flush=True)
    pairs = pairs.drop_duplicates().sort_values(PAIR_COLUMNS, ignore_index=True)
    provenance.update({
        "review_papers": len(reviews),
        "reviews_without_retained_references": int((counts == 0).sum()),
        "raw_reference_edges": raw_edges,
        "distinct_pairs": len(pairs),
        "duplicate_edges_removed": raw_edges - len(pairs),
        "distinct_cited_papers": int(pairs.CitedPaperID.nunique()),
        "cohort_reference_counts_checked": "references" in reviews,
    })
    if len(rows):
        del row, col, keep
    del rows, cols, papers, journal, is_review
    if ranking_paths:
        pairs, provenance["ranking"] = add_cited_ranks(
            pairs, ranking_paths["main_csv"], ranking_paths["journal_ids"],
            ranking_paths.get("rank_check_csv"))
    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()

    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete CSV without replacing an existing result, even on a race.
    with temporary.open("x") as handle:
        try:
            pairs.to_csv(handle, index=False)
            handle.flush()
            os.link(temporary, output)
        finally:
            temporary.unlink()
    with metadata.open("x") as handle:
        json.dump(provenance, handle, indent=2)
        handle.write("\n")
    print(f"Saved {len(pairs):,} distinct pairs to {output}", flush=True)
    print(f"Removed {raw_edges - len(pairs):,} duplicate edges; summary: {metadata}", flush=True)


if __name__ == "__main__":
    main()
