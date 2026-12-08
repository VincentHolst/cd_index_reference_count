#!/usr/bin/env python3
"""Influence flags for references removed in the pruning experiment (Fig. S8).

Three steps, run in order:
  sample  draw the 10,000 focal papers (seed 42) from the processed targeted pruning table
  fetch   retrieve Semantic Scholar influence flags for their references
  build   compare the incidental-citation share of the removed references with that
          of all references and write the inputs of Fig. S8
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

SAMPLE_SIZE = 10000
SEED = 42
PREFIX = 'SciSciNet_df_targeted_pruning_month_1945_2017_levels2_maxreferences50'
MAPPING_NAME = PREFIX + '_v2_sample_paper_id_pruned_reference_level1.csv'
COVERAGE_NAME = 's8_annotation_coverage_v2.csv'
COMPARISON_NAME = 's8_paper_comparison_v2.csv'
REPORT_NAME = 's8_citation_influence_v2_refresh_report.json'
SELECTED = 'paper_id_pruned_reference_level1'
EXCLUDED_FIELDS = ['Art', 'History', 'Philosophy', 'Not defined']
RAW_COLUMNS = ['paper_id', 'publication_date', 'references', 'pruned_index_level1']
API_BASE = 'https://api.semanticscholar.org/graph/v1/paper'
API_FIELDS = 'isInfluential,externalIds'
ANNOTATION_COLUMNS = ['citing_paper_id', 'cited_paper_id', 'isInfluential']


def require(condition, message):
    if not np.asarray(condition).all():
        raise ValueError(message)


def integer_values(values, name):
    numeric = pd.to_numeric(values, errors='raise')
    require(numeric.notna() & np.isfinite(numeric) & (numeric == np.floor(numeric)),
            f'Missing or noninteger {name}')
    return numeric.astype('int64')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


# Step 1: sample

def sample(args):
    """Same draw as pandas' DataFrame.sample(n=10000, random_state=42) on the table."""
    ids = pd.read_csv(args.targeted, usecols=['paper_id'])['paper_id'].to_numpy()
    positions = np.random.RandomState(SEED).choice(len(ids), size=SAMPLE_SIZE, replace=False)
    pd.DataFrame({'paper_id': ids[positions]}).to_csv(args.output, index=False, mode='x')
    print(f'Drew {SAMPLE_SIZE:,} of {len(ids):,} papers', flush=True)


# Step 2: fetch

def request_with_retries(url, params, headers, timeout):
    import requests
    for attempt in range(6):
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code in (429, 500, 502, 503, 504):
            # Respect Retry-After if present; otherwise exponential backoff
            retry_after = resp.headers.get('Retry-After')
            try:
                sleep_s = float(retry_after) if retry_after else 2 ** attempt
            except ValueError:
                sleep_s = 2 ** attempt
            time.sleep(min(sleep_s, 30))
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


def fetch_references(paper_id, headers, timeout=60.0, per_page=1000):
    """Fetch reference edges with external paper IDs and influence flags."""
    edges, offset = [], 0
    while True:
        params = {'fields': API_FIELDS, 'limit': per_page, 'offset': offset}
        data = request_with_retries(f'{API_BASE}/{paper_id}/references', params, headers, timeout).json().get('data', [])
        if not data:
            break
        edges.extend(data)
        offset += len(data)
        if len(data) < per_page:
            break
    return edges


def annotation_rows(edges, citing_paper_id):
    """Return the paper IDs and influence flag for each reference."""
    rows = []
    for edge in edges:
        external_ids = (edge.get('citedPaper') or {}).get('externalIds')
        mag = external_ids.get('MAG') if isinstance(external_ids, dict) else None
        rows.append({'citing_paper_id': citing_paper_id,
                     'cited_paper_id': (str(mag).strip() or None) if mag is not None else None,
                     'isInfluential': edge.get('isInfluential')})
    return rows


def fetch(args):
    key = os.environ.get('SEMANTIC_SCHOLAR_API_KEY')
    headers = {'x-api-key': key} if key else {}
    ids = pd.read_csv(args.sample)['paper_id']
    if args.limit:
        ids = ids.iloc[:args.limit]
    rows = []
    for i, citing_paper_id in enumerate(ids):
        try:
            rows.extend(annotation_rows(fetch_references(f'MAG:{citing_paper_id}', headers), citing_paper_id))
        except Exception as exc:
            print(f'Error for {citing_paper_id}: {exc}', flush=True)
        if (i + 1) % 100 == 0:
            print(f'Fetched {i + 1:,}/{len(ids):,} papers', flush=True)
        time.sleep(1.1)
    pd.DataFrame(rows, columns=ANNOTATION_COLUMNS).to_csv(args.output, index=False, mode='x')


# Step 3: build

def load_annotations(path):
    annotations = pd.read_csv(path, usecols=ANNOTATION_COLUMNS)
    annotations = annotations.loc[annotations.cited_paper_id.notna()].copy()
    for col in ('citing_paper_id', 'cited_paper_id'):
        annotations[col] = integer_values(annotations[col], col)
    value = annotations.isInfluential.astype('string').str.lower()
    parsed = value.map({'true': 1., 'false': 0., '1': 1., '0': 0., '1.0': 1., '0.0': 0.})
    require(annotations.isInfluential.isna() | parsed.notna(), 'Unrecognized influence annotation')
    annotations['isInfluential'] = parsed.astype(float)
    require(~annotations.duplicated(['citing_paper_id', 'cited_paper_id']), 'Duplicate annotation pairs')
    return annotations


def focal_start(path):
    match = re.search(r'_month_(\d{4})_(\d{2})_\d{4}_\d{2}_', Path(path).name)
    require(match is not None, f'No focal months in the file name: {Path(path).name}')
    return match.groups()


def extract_sample(ids, main_files, chunk_size):
    """Pruning results of the sampled papers, read from the raw main pruning files."""
    frames = []
    for path in sorted(main_files, key=focal_start):
        for chunk in pd.read_csv(path, usecols=RAW_COLUMNS, chunksize=chunk_size):
            subset = chunk.loc[chunk.paper_id.isin(ids)]
            if len(subset):
                frames.append(subset.copy())
    require(bool(frames), 'No sample rows found')
    result = pd.concat(frames, ignore_index=True)
    require(result.paper_id.is_unique, 'Sample appears in multiple raw rows')
    require(set(result.paper_id) == set(ids), 'Raw files do not cover the sample')
    result = result.set_index('paper_id').loc[ids].reset_index()
    for col in ('paper_id', 'references', 'pruned_index_level1'):
        result[col] = integer_values(result[col], col)
    # References always predate the focal paper, so this network cutoff drops none.
    result['network_end_year'] = pd.to_datetime(result.publication_date).dt.year + 5
    return result


def choose_reference(neighbors, years, network_end, ordinal, expected_count):
    ordered = sorted(v for v in neighbors if years[v] <= network_end)
    require(len(ordered) == expected_count, 'Reconstructed reference count differs')
    require(0 <= ordinal < len(ordered), 'Pruned reference ordinal out of bounds')
    return ordered[ordinal]


def reconstruct(corrected, annotations, graph_dir, chunk_size):
    """Find the removed reference in the citation network (references ordered by node)."""
    names = dict(papers='node_list', dates='publication_date_DAY', years='year',
                 rows='adjacency_matrix_rows', cols='adjacency_matrix_cols',
                 doctype='DocType', field='Field_Name')
    paths = {key: Path(graph_dir) / f'SciSciNet_{name}.npy' for key, name in names.items()}
    papers = np.load(paths['papers'], mmap_mode='r')
    dates = np.load(paths['dates'], mmap_mode='r')
    years = np.load(paths['years'], mmap_mode='r')
    eligible = np.load(paths['doctype'], allow_pickle=True) == 'Journal'
    eligible &= ~np.isin(np.load(paths['field'], allow_pickle=True), EXCLUDED_FIELDS)
    wanted = np.unique(np.concatenate([corrected.paper_id.to_numpy(), annotations.cited_paper_id.to_numpy()]))
    lookup = {}
    for start in range(0, len(papers), chunk_size):
        block = papers[start:start + chunk_size]
        for pos in np.flatnonzero(np.isin(block, wanted)):
            paper_id = int(block[pos])
            require(paper_id not in lookup, 'Duplicate graph PaperID')
            lookup[paper_id] = start + int(pos)
    require(set(corrected.paper_id).issubset(lookup), 'Sample PaperID missing from graph')
    annotated_ids = {int(i) for i in annotations.cited_paper_id.unique()
                     if i in lookup and eligible[lookup[i]]}
    eligible_annotations = annotations.loc[annotations.cited_paper_id.isin(annotated_ids)].copy()
    # Annotation eligibility uses journal and field only; the pruning network starts in 1900.
    eligible &= years >= 1900
    focal_nodes = np.array([lookup[i] for i in corrected.paper_id], dtype=np.int64)
    require(eligible[focal_nodes], 'Ineligible focal paper')
    focal_mask = np.zeros(len(papers), dtype=bool)
    focal_mask[focal_nodes] = True
    outgoing = {int(i): set() for i in focal_nodes}
    rows, cols = np.load(paths['rows'], mmap_mode='r'), np.load(paths['cols'], mmap_mode='r')
    for start in range(0, len(rows), chunk_size):
        rr, cc = rows[start:start + chunk_size], cols[start:start + chunk_size]
        keep = focal_mask[rr]
        rr, cc = rr[keep], cc[keep]
        # References to earlier months only, as in the pruning experiment
        keep = eligible[cc] & (dates[rr].astype('datetime64[M]') > dates[cc].astype('datetime64[M]'))
        for u, v in zip(rr[keep], cc[keep]):
            u, v = int(u), int(v)
            require(v not in outgoing[u], 'Duplicate focal edge requires weighted reconstruction')
            outgoing[u].add(v)
    corrected = corrected.copy()
    corrected[SELECTED] = [
        int(papers[choose_reference(outgoing[int(focal_nodes[pos])], years, int(row.network_end_year),
                                    int(row.pruned_index_level1), int(row.references))])
        for pos, row in corrected.iterrows()]
    return corrected, eligible_annotations


def build_comparison(mapping, annotations):
    annotations = annotations.copy()
    annotations['isIncidental'] = 1 - annotations.isInfluential
    stats = annotations.groupby('citing_paper_id').agg(
        eligible_annotation_pairs=('cited_paper_id', 'size'),
        known_annotation_count=('isInfluential', 'count'),
        has_influential=('isInfluential', lambda x: bool((x == 1).any())),
        all_references_incidental=('isIncidental', 'mean'))
    coverage = mapping[['paper_id', SELECTED]].rename(columns={'paper_id': 'citing_paper_id'}).merge(
        stats, on='citing_paper_id', how='left', validate='one_to_one')
    pairs = annotations[ANNOTATION_COLUMNS].rename(
        columns={'cited_paper_id': SELECTED, 'isInfluential': 'selected_influential'})
    pairs['selected_pair_cached'] = True
    coverage = coverage.merge(pairs, on=['citing_paper_id', SELECTED], how='left', validate='one_to_one')
    coverage['selected_pair_cached'] = coverage.selected_pair_cached.eq(True)
    coverage['selected_eligible'] = coverage.has_influential.eq(True) & coverage.selected_influential.notna()
    for column in ['eligible_annotation_pairs', 'known_annotation_count']:
        coverage[column] = coverage[column].fillna(0).astype(int)
    coverage['has_influential'] = coverage.has_influential.eq(True)
    return coverage


def summarize(coverage, which, n_boot, seed):
    subset = coverage.loc[coverage[f'{which}_eligible']].copy()
    n = len(subset)
    if not n:
        return {'papers': 0}
    values = np.column_stack([1 - subset[f'{which}_influential'], subset.all_references_incidental])
    values = np.column_stack([values, values[:, 0] - values[:, 1]])
    rng = np.random.default_rng(seed)
    bootstrap = []
    for start in range(0, n_boot, 256):
        indices = rng.integers(0, n, size=(min(256, n_boot - start), n))
        bootstrap.append(values[indices].mean(axis=1))
    intervals = np.quantile(np.concatenate(bootstrap), [.025, .975], axis=0)
    labels = ['pruned_incidental', 'all_references_incidental_equal_paper', 'paired_difference']
    result = dict(papers=n, known_reference_annotations=int(subset.known_annotation_count.sum()),
                  all_references_incidental_pooled=float(np.average(
                      subset.all_references_incidental, weights=subset.known_annotation_count)))
    for col, name in enumerate(labels):
        result[name] = dict(mean=float(values[:, col].mean()), ci95=intervals[:, col].tolist())
    return result


def build(args):
    ids = integer_values(pd.read_csv(args.sample)['paper_id'], 'paper_id').to_numpy()
    require(len(np.unique(ids)) == len(ids), 'Duplicate sample IDs')
    annotations = load_annotations(args.annotations)
    require(set(annotations.citing_paper_id).issubset(ids), 'Annotations outside the sample')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    corrected = extract_sample(ids, args.main, args.chunk_size)
    mapping, eligible = reconstruct(corrected, annotations, args.graph_dir, args.edge_chunk)
    coverage = build_comparison(mapping, eligible)
    # One row per S8-eligible paper: removed reference incidental (1/0) and share of incidental references
    paired = coverage.loc[coverage.selected_eligible,
                          ['citing_paper_id', SELECTED, 'selected_influential', 'all_references_incidental',
                           'known_annotation_count']].copy()
    paired['pruned_incidental'] = 1 - paired.pop('selected_influential')
    paired['incidental_difference'] = paired.pruned_incidental - paired.all_references_incidental
    for name, table in [(MAPPING_NAME, mapping), (COVERAGE_NAME, coverage), (COMPARISON_NAME, paired)]:
        table.to_csv(args.output_dir / name, index=False, mode='x')
    report = dict(
        passed=True, sample_size=len(ids),
        coverage=dict(sample_with_eligible_annotations=int((coverage.eligible_annotation_pairs > 0).sum()),
                      sample_with_influential_annotation=int(coverage.has_influential.sum()),
                      selected_pair_cached=int(coverage.selected_pair_cached.sum()),
                      selected_influence_known=int(coverage.selected_influential.notna().sum())),
        bootstrap=dict(unit='paper; same resampled papers for both groups and difference',
                       draws=args.n_boot, seed=args.seed, method='percentile'),
        comparison={'selected': summarize(coverage, 'selected', args.n_boot, args.seed)},
        outputs={name: {'sha256': sha256(args.output_dir / name)}
                 for name in (MAPPING_NAME, COVERAGE_NAME, COMPARISON_NAME)})
    with (args.output_dir / REPORT_NAME).open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: report[k] for k in ('coverage', 'comparison')}, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest='step', required=True)
    step = steps.add_parser('sample', help='Draw the 10,000 focal papers')
    step.add_argument('--targeted', type=Path, required=True, help='Processed targeted pruning table')
    step.add_argument('--output', type=Path, required=True, help='Sample CSV (paper_id)')
    step.set_defaults(run=sample)
    step = steps.add_parser('fetch', help='Retrieve citation influence flags from Semantic Scholar')
    step.add_argument('--sample', type=Path, required=True)
    step.add_argument('--output', type=Path, required=True, help='Annotations CSV')
    step.add_argument('--limit', type=int, help='Only the first N sample papers, for a trial run')
    step.set_defaults(run=fetch)
    step = steps.add_parser('build', help='Write the inputs of Fig. S8')
    step.add_argument('--sample', type=Path, required=True)
    step.add_argument('--annotations', type=Path, required=True)
    step.add_argument('--main', type=Path, nargs='+', required=True, help='Raw main pruning CSVs')
    step.add_argument('--graph-dir', type=Path, required=True, help='Folder with the SciSciNet arrays')
    step.add_argument('--output-dir', type=Path, required=True)
    step.add_argument('--chunk-size', type=int, default=250000)
    step.add_argument('--edge-chunk', type=int, default=2000000)
    step.add_argument('--n-boot', type=int, default=10000)
    step.add_argument('--seed', type=int, default=42)
    step.set_defaults(run=build)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
