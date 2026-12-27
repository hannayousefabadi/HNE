"""src/hne/signature_scoring/paths.py

Gene-set files and outputs of the signature-scoring exploration. Kept apart from tile_signature_matrix/,
which holds the main pipeline's targets.
"""
from hne.core.config import ROOT, RESULTS

GENE_SETS_DIR = ROOT / "gene_sets"
SIGNATURE_SCORING = RESULTS / "signature_scoring"
SPOT_SCORES = SIGNATURE_SCORING / "spot_scores"

for path in [SIGNATURE_SCORING, SPOT_SCORES]:
    path.mkdir(parents=True, exist_ok=True)
