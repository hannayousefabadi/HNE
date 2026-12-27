"""Cohort-wide exploratory purity/depth analysis. Run on the S3-connected server.

Reads the existing tumor-tile matrices and out-of-fold predictions, plus each
patient's h5ad and spot coordinates from S3. Writes only separate exploratory
outputs; module-score tile means are diagnostics, not proposed final targets.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from hne.core.config import PROCESSED_VERSION
from hne.core.data_io import load_spots, load_visium
from hne.core.paths import PATIENTS, RESULTS, TILES_SIGNATURE_MATRIX
from hne.signature_scoring.gene_sets import load_gene_sets
from hne.signature_scoring.scoring import score_gene_sets
from hne.signature_scoring.spots import spot_table
import hne.signature_scoring.scoring as scoring_module
import hne.signature_scoring.spots as spots_module

CONFIG = {
    'gene_sets': ['FMRP_bulk', 'FMRP_all', 'APM4', 'APM12', 'Cell_cycle', 'YAP', 'WNT', 'EMT'],
    'n_bins': 25, 'ctrl_size': 50, 'seed': 0,
    'min_tiles': 10, 'bootstrap_samples': 2000,
    # Resume only when the config, gene lists, tile matrix and S3 version match.
    'resume': True,
}
OUTPUT = RESULTS / 'signature_scoring' / 'purity_depth_cohort'
SIGNATURES = ['FMRP', 'Cell_cycle', 'YAP', 'WNT', 'EMT']
MODELS = {'ridge': RESULTS / 'phase1_ridge' / 'cv_predictions.csv',
          'abmil': RESULTS / 'phase2_abmil' / 'cv_predictions.csv'}


def correlation(x, y, method='spearman'):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return (spearmanr(x, y) if method == 'spearman' else pearsonr(x, y)).statistic


def partial_correlation(y, pred, covariates):
    y, pred, z = np.asarray(y, float), np.asarray(pred, float), np.asarray(covariates, float)
    valid = np.isfinite(y) & np.isfinite(pred) & np.isfinite(z).all(axis=1)
    y, pred, z = y[valid], pred[valid], z[valid]
    design = np.column_stack((np.ones(len(z)), z))
    if len(y) <= design.shape[1] + 1 or np.linalg.matrix_rank(design) < design.shape[1]:
        return np.nan
    y_res = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    pred_res = pred - design @ np.linalg.lstsq(design, pred, rcond=None)[0]
    if np.linalg.norm(y_res) <= 1e-10 * max(1.0, np.linalg.norm(y)) or np.linalg.norm(pred_res) <= 1e-10 * max(1.0, np.linalg.norm(pred)):
        return np.nan
    return correlation(y_res, pred_res, 'pearson')


def matrix_paths():
    files = sorted(p for p in TILES_SIGNATURE_MATRIX.glob('tiles_signature_matrix_*.csv')
                   if p.name != 'tiles_signature_matrix_cohort.csv')
    if not files:
        raise RuntimeError('No patient tile matrices; run preprocessing first')
    return files


def fingerprint(path, sets):
    payload = {'config': CONFIG, 'sets': sets, 'version': PROCESSED_VERSION,
               'tile_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'code_sha256': [hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in [__file__, scoring_module.__file__, spots_module.__file__]]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def prepare_patient(path, sets):
    tile = pd.read_csv(path, dtype={'tile_id': str})
    if tile.empty or tile.patient_id.nunique() != 1 or tile.tile_id.duplicated().any():
        raise ValueError(f'Invalid patient matrix: {path}')
    patient = tile.patient_id.iloc[0]
    if patient not in PATIENTS:
        raise KeyError(f'{patient} missing from cohort manifest')
    if path.name != f'tiles_signature_matrix_{patient}.csv':
        raise ValueError(f'Patient ID does not match file: {path}')
    dest = OUTPUT / 'patients' / f'{patient}.csv'
    metadata_path = dest.with_suffix('.json')
    expected = fingerprint(path, sets)
    if CONFIG['resume'] and dest.exists() and metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        if meta.get('fingerprint') == expected and meta.get('csv_sha256') == hashlib.sha256(dest.read_bytes()).hexdigest():
            cached = pd.read_csv(dest, dtype={'tile_id': str})
            return patient, tile, cached, meta['spot_correlations']
    print(f'Processing {patient} from S3', flush=True)
    vis = load_visium(PATIENTS[patient], keep_layers=['log_norm_count', 'raw_count'])
    spots = spot_table(vis, load_spots(PATIENTS[patient]), tile, patient)
    if spots.empty or spots.index.duplicated().any() or spots[['tumor_fraction', 'genes_detected', 'total_counts']].isna().any().any():
        raise ValueError(f'{patient}: missing/duplicate spot data')
    scores, coverage = score_gene_sets(vis[spots.index].copy(), sets, CONFIG['n_bins'], CONFIG['ctrl_size'], CONFIG['seed'])
    spots = spots.join(scores, validate='one_to_one')
    tumor = spots[spots.tumor_tile].copy()
    if tumor.empty or tumor[scores.columns].isna().any().any():
        raise ValueError(f'{patient}: missing tumor spot scores')
    spot_corr = []
    for score in list(scores.columns) + ['tumor_fraction']:
        for cov in ['genes_detected', 'total_counts', 'tumor_fraction']:
            if score != cov:
                spot_corr.append({'patient_id': patient, 'level': 'spot', 'score': score,
                                  'covariate': cov, 'n': len(tumor), 'rho': correlation(tumor[score], tumor[cov])})
    tile_means = tumor.groupby('tile_id')[['genes_detected', 'total_counts'] + list(scores.columns)].mean().reset_index()
    joined = tile.merge(tile_means, on='tile_id', how='left', validate='one_to_one')
    if joined[['genes_detected', 'total_counts'] + list(scores.columns)].isna().any().any():
        raise ValueError(f'{patient}: missing tile score/depth')
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.tmp')
    joined.to_csv(temp, index=False)
    temp.replace(dest)
    metadata_path.write_text(json.dumps({'fingerprint': expected, 'csv_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
                                        'coverage': coverage, 'spot_correlations': spot_corr}, indent=2))
    return patient, tile, joined, spot_corr


def load_predictions(path):
    if not path.exists():
        raise FileNotFoundError(path)
    p = pd.read_csv(path, dtype={'tile_id': str})
    if p.duplicated(['patient_id', 'tile_id', 'target']).any():
        raise ValueError(f'Duplicate predictions: {path}')
    return p


def summarize(frame, group_cols, value, nboot, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for key, group in frame.groupby(group_cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        values = group[value].dropna().to_numpy()
        if not len(values):
            continue
        means = rng.choice(values, (nboot, len(values)), replace=True).mean(axis=1)
        rows.append(dict(zip(group_cols, key), n_patients=len(values), mean=values.mean(), median=np.median(values),
                         ci_low=np.quantile(means, .025), ci_high=np.quantile(means, .975)))
    return pd.DataFrame(rows)


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sets = load_gene_sets(CONFIG['gene_sets'])
    predictions = {name: load_predictions(path) for name, path in MODELS.items()}
    correlations, model_rows, seen = [], [], set()
    for path in matrix_paths():
        patient, original, tile, spot_rows = prepare_patient(path, sets)
        if patient in seen:
            raise ValueError(f'Duplicate patient matrix: {patient}')
        seen.add(patient)
        correlations.extend(spot_rows)
        columns = [c for c in tile.columns if c.endswith(('_module', '_updown'))]
        columns += [f'{s}_signature_score' for s in SIGNATURES] + ['tile_purity']
        for score in columns:
            for cov in ['genes_detected', 'total_counts', 'tile_purity']:
                if score != cov:
                    correlations.append({'patient_id': patient, 'level': 'tile', 'score': score,
                                         'covariate': cov, 'n': len(tile), 'rho': correlation(tile[score], tile[cov])})
        for model, pred in predictions.items():
            for sig in SIGNATURES:
                part = pred[(pred.patient_id == patient) & (pred.target == sig)]
                if part.empty:
                    raise ValueError(f'{patient} {model} {sig}: no saved predictions')
                matched = part.merge(tile, on=['patient_id', 'tile_id'], validate='one_to_one', how='left', indicator=True)
                if not part.empty and ((matched['_merge'] != 'both').any() or not np.allclose(matched.y_true, matched[f'{sig}_signature_score'], equal_nan=True)):
                    raise ValueError(f'{patient} {model} {sig}: prediction/target mismatch')
                if len(matched) < CONFIG['min_tiles']:
                    model_rows.append({'patient_id': patient, 'model': model, 'target': sig, 'n': len(matched), 'status': 'too_few_tiles'})
                    continue
                y, yhat = matched.y_true, matched.mu_pred
                row = {'patient_id': patient, 'model': model, 'target': sig, 'n': len(matched), 'status': 'ok',
                       'raw': correlation(y, yhat, 'pearson')}
                for name, cols in [('purity', ['tile_purity']), ('genes_detected', ['genes_detected']),
                                   ('total_counts', ['total_counts']), ('purity_genes', ['tile_purity', 'genes_detected']),
                                   ('purity_counts', ['tile_purity', 'total_counts'])]:
                    row[name] = partial_correlation(y, yhat, matched[cols])
                model_rows.append(row)
    for model, pred in predictions.items():
        extra = set(pred.patient_id) - seen
        if extra:
            raise ValueError(f'{model}: predictions for patients without matrices: {sorted(extra)}')
    assoc, models = pd.DataFrame(correlations), pd.DataFrame(model_rows)
    assoc.to_csv(OUTPUT / 'associations_per_patient.csv', index=False)
    models.to_csv(OUTPUT / 'model_correlations_per_patient.csv', index=False)
    summarize(assoc, ['level', 'score', 'covariate'], 'rho', CONFIG['bootstrap_samples'], CONFIG['seed']).to_csv(OUTPUT / 'associations_summary.csv', index=False)
    long = models.melt(id_vars=['patient_id', 'model', 'target', 'n', 'status'], value_vars=['raw', 'purity', 'genes_detected', 'total_counts', 'purity_genes', 'purity_counts'], var_name='adjustment', value_name='r')
    summarize(long, ['model', 'target', 'adjustment'], 'r', CONFIG['bootstrap_samples'], CONFIG['seed']).to_csv(OUTPUT / 'model_correlations_summary.csv', index=False)
    (OUTPUT / 'run_summary.json').write_text(json.dumps({'patients': sorted(seen), 'n_patients': len(seen), 'config': CONFIG,
        'processed_version': PROCESSED_VERSION, 'note': 'exploratory; YAP existing target uses tafazzin; cached S3 paths may change in place'}, indent=2))
    print(f'Finished {len(seen)} patients. Results: {OUTPUT}', flush=True)


if __name__ == '__main__':
    run()
