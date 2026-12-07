"""scripts/additional_signatures/plot_fmrp_variants_vs_fmr1.py

Runs locally from the pushed spot tables. The bulk and all FMRP signatures against FMR1 expression (the gene that
codes FMRP), with the same up / down check as for APM: if the signatures follow FMR1, the FMRP-active up set rises
with FMR1 and the down set falls, so patients land in the bottom-right quadrant. Done for each scoring method
(ssGSEA, module score, singscore), once plain and once with a partial Spearman rho controlling for spot depth
(total_counts, n_genes_detected). FMR1_expression is log1p CPM over all cancer-dominant spots, zeros included.
Writes:
  results/additional_signatures/plots/fmrp_updown_vs_fmr1_{method}[_depth_adjusted].png
  results/additional_signatures/fmrp_updown_vs_fmr1_summary.csv / _per_patient.csv (all methods, column "adjusted")
"""
import pandas as pd

from hne.additional_signatures import association
from hne.additional_signatures.analysis_config import CANCER_DOMINANT_THRESHOLD, EXCLUDED_PATIENTS
from hne.additional_signatures.paths import (ADDITIONAL_SIGNATURES, ADDITIONAL_SIGNATURES_PLOTS,
                                             NAIVE_PATIENTS_CSV, SPOT_TABLES)

CONFIG = {                            # same values as plot_fmrp_variant_maps.py
    "min_spots_per_patient": 50,
    "n_boot": 2000,
    "seed": 0,
}
DEPTH = ["total_counts", "n_genes_detected"]
COMPOSITES = {"bulk": ("FMRP_bulk_up", "FMRP_bulk_down"),
              "all": ("FMRP_all_up", "FMRP_all_down")}
# method -> (column suffix of every set, label in the title)
METHODS = {"ssgsea": ("_score", "ssGSEA"),
           "module": ("_module_score", "module score"),
           "singscore": ("_singscore", "singscore")}
TARGET = {"FMR1": "FMR1_expression"}

patients = association.analysis_patients(NAIVE_PATIENTS_CSV, SPOT_TABLES, EXCLUDED_PATIENTS)
spots = association.load_spot_tables(SPOT_TABLES, patients)
needed = [*TARGET.values(), *DEPTH,
          *(f"{s}{suffix}" for suffix, _ in METHODS.values() for pair in COMPOSITES.values() for s in pair)]
absent = [c for c in needed if c not in spots.columns]
if absent:
    raise KeyError(f"spot tables lack {absent}: run the add_* scripts on the server and push the tables")
dominant = spots[spots["tumor_fraction"] >= CANCER_DOMINANT_THRESHOLD]
print(f"{len(dominant):,} cancer-dominant spots of {len(patients)} patients; "
      f"FMR1 detected in {(dominant['FMR1_expression'] > 0).mean():.1%}")

summaries, per_patients = [], []
for method, (suffix, label) in METHODS.items():
    composites = {kind: (f"{up}{suffix}", f"{down}{suffix}") for kind, (up, down) in COMPOSITES.items()}
    for tag, covariates in (("", None), ("_depth_adjusted", DEPTH)):
        per_patient, summary = association.plot_updown_opposition(
            dominant, composites, TARGET, ADDITIONAL_SIGNATURES_PLOTS / f"fmrp_updown_vs_fmr1_{method}{tag}.png",
            CONFIG["min_spots_per_patient"], CONFIG["n_boot"], CONFIG["seed"], covariates=covariates,
            score_method=label, target_name="FMR1 expression")
        meta = {"method": method, "adjusted": covariates is not None}
        summaries.append(summary.assign(**meta))
        per_patients.append(per_patient.assign(**meta))

summary = pd.concat(summaries, ignore_index=True).rename(columns={"apm": "target"})
summary.to_csv(ADDITIONAL_SIGNATURES / "fmrp_updown_vs_fmr1_summary.csv", index=False)
pd.concat(per_patients, ignore_index=True).rename(columns={"apm": "target"}).to_csv(
    ADDITIONAL_SIGNATURES / "fmrp_updown_vs_fmr1_per_patient.csv", index=False)
print(summary.round(3).to_string(index=False))
print("plots in", ADDITIONAL_SIGNATURES_PLOTS)
