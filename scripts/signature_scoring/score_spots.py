"""scripts/signature_scoring/score_spots.py

Runs on the server (needs the h5ads on S3). For every patient with a tile matrix in tile_signature_matrix/,
scores the candidate gene sets in CONFIG per spot with the methods in testing (hne.signature_scoring.scoring:
module score, and up - down for sets with a down list) and writes one table per patient to
results/signature_scoring/spot_scores/{patient_id}.csv: spot context (tile, tumor tile flag, tumor fraction,
depth) plus the score columns, and {patient_id}_coverage.json with the genes present per list.
No tile summary is made here. A table that already has every score column is skipped.
"""
import json
import logging

import pandas as pd

from hne.core.data_io import load_spots, load_visium
from hne.core.paths import PATIENTS, TILES_SIGNATURE_MATRIX
from hne.signature_scoring.gene_sets import load_gene_sets
from hne.signature_scoring.paths import SPOT_SCORES
from hne.signature_scoring.scoring import score_gene_sets
from hne.signature_scoring.spots import spot_table

CONFIG = {
    # file names in gene_sets/ (without .json); all candidates, none final
    "gene_sets": ["FMRP_bulk", "FMRP_all", "APM4", "APM12", "Cell_cycle", "YAP", "WNT", "EMT"],
    "n_bins": 25, "ctrl_size": 50, "seed": 0,     # scanpy.tl.score_genes defaults, seed fixed
}

for noisy in ("botocore", "boto3", "s3transfer", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.CRITICAL)

gene_sets = load_gene_sets(CONFIG["gene_sets"])
columns = [f"{name}_{part}" for name, s in gene_sets.items()
           for part in (["up_module", "down_module", "updown"] if s["down"] else ["up_module"])]
matrices = sorted(p for p in TILES_SIGNATURE_MATRIX.glob("tiles_signature_matrix_*.csv")
                  if p.name != "tiles_signature_matrix_cohort.csv")
if not matrices:
    raise RuntimeError(f"no tile matrix in {TILES_SIGNATURE_MATRIX}, run preprocessing first")

for i, matrix_path in enumerate(matrices, 1):
    tile_matrix = pd.read_csv(matrix_path)
    patient_id = tile_matrix["patient_id"].iloc[0]
    out = SPOT_SCORES / f"{patient_id}.csv"
    if out.exists() and set(columns) <= set(pd.read_csv(out, nrows=0).columns):
        print(f"[{i}/{len(matrices)}] {patient_id}: done already")
        continue
    vis = load_visium(PATIENTS[patient_id], keep_layers=["log_norm_count", "raw_count"])
    spots = spot_table(vis, load_spots(PATIENTS[patient_id]), tile_matrix, patient_id)
    scores, coverage = score_gene_sets(vis[spots.index].copy(), gene_sets,
                                       CONFIG["n_bins"], CONFIG["ctrl_size"], CONFIG["seed"])
    spots.join(scores).to_csv(out)
    (SPOT_SCORES / f"{patient_id}_coverage.json").write_text(json.dumps(coverage, indent=1))
    print(f"[{i}/{len(matrices)}] {patient_id}: {len(spots)} spots, {int(spots['tumor_tile'].sum())} in tumor tiles")
