"""scripts/signature_scoring/check_depth.py

Local, from the tables of score_spots.py. How much each score follows depth inside each patient, over the spots
of tumor tiles: Spearman rho of the score with genes detected per spot, and of the tile mean score with the tile
mean genes detected (a diagnostic only; the tile target is not decided). Writes depth_per_patient.csv and
depth_summary.csv (median rho over patients, patients with rho > 0) to results/signature_scoring/.
"""
import pandas as pd
from scipy.stats import spearmanr

from hne.signature_scoring.paths import SIGNATURE_SCORING, SPOT_SCORES

CONFIG = {"depth": "genes_detected"}

tables = sorted(SPOT_SCORES.glob("*.csv"))
if not tables:
    raise RuntimeError(f"no spot table in {SPOT_SCORES}, run score_spots.py on the server")

rows = []
for path in tables:
    spots = pd.read_csv(path)
    spots = spots[spots["tumor_tile"]]
    scores = [c for c in spots.columns if c.endswith(("_module", "_updown"))]
    tiles = spots.groupby("tile_id")[[CONFIG["depth"], *scores]].mean()
    for score in scores:
        rows.append({"patient_id": path.stem, "score": score, "n_spots": len(spots), "n_tiles": len(tiles),
                     "spot_rho": spearmanr(spots[score], spots[CONFIG["depth"]])[0],
                     "tile_rho": spearmanr(tiles[score], tiles[CONFIG["depth"]])[0]})

per_patient = pd.DataFrame(rows)
summary = per_patient.groupby("score").agg(
    n_patients=("patient_id", "count"),
    spot_rho_median=("spot_rho", "median"), spot_rho_positive=("spot_rho", lambda r: int((r > 0).sum())),
    tile_rho_median=("tile_rho", "median"), tile_rho_positive=("tile_rho", lambda r: int((r > 0).sum())))
per_patient.to_csv(SIGNATURE_SCORING / "depth_per_patient.csv", index=False)
summary.to_csv(SIGNATURE_SCORING / "depth_summary.csv")
print(summary.round(2).to_string())
