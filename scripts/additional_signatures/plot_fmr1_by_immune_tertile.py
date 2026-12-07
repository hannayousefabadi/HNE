"""scripts/additional_signatures/plot_fmr1_by_immune_tertile.py

Runs locally from the pushed spot tables. Does the association of APM and FMRP with FMR1 change with immune count?
Inside each patient the cancer-dominant spots are cut into immune-count tertiles (low / mid / high); in each tertile
the per-patient Spearman rho of a score with FMR1_expression is computed plain and as a partial rho controlling for
spot depth (total_counts, n_genes_detected), then summarised over patients (mean, patient-bootstrap CI).
The grey dashed line is what depth alone predicts for the plain rho: per patient rho(FMR1, genes detected) x
rho(score, genes detected), averaged over patients. The last panel shows rho(FMR1, genes detected) per tertile: depth
varies more inside the low-immune spots, so FMR1 and the scores follow it more there and the plain rho is larger.
Writes plots/fmr1_association_by_immune_tertile.png and fmr1_association_by_immune_tertile.csv.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hne.additional_signatures import association
from hne.additional_signatures.analysis_config import CANCER_DOMINANT_THRESHOLD, EXCLUDED_PATIENTS
from hne.additional_signatures.paths import (ADDITIONAL_SIGNATURES, ADDITIONAL_SIGNATURES_PLOTS,
                                             NAIVE_PATIENTS_CSV, SPOT_TABLES)

CONFIG = {
    "min_spots_per_patient": 30,   # per tertile (a tertile holds a third of a patient's spots)
    "n_boot": 2000,
    "seed": 0,
}
SCORES = {"APM4": "APM4_score", "APM12": "APM12_score", "FMRP (bulk up)": "FMRP_score"}
GENE = "FMR1_expression"
DEPTH = ["total_counts", "n_genes_detected"]
TERTILES = ["low", "mid", "high"]
RAW, ADJUSTED = "#2a78d6", "#e0742b"   # validated pair (dataviz validator, light)
INK, MUTED = association.INK, association.MUTED

patients = association.analysis_patients(NAIVE_PATIENTS_CSV, SPOT_TABLES, EXCLUDED_PATIENTS)
spots = association.load_spot_tables(SPOT_TABLES, patients)
absent = [c for c in [*SCORES.values(), GENE, *DEPTH] if c not in spots.columns]
if absent:
    raise KeyError(f"spot tables lack {absent}: run add_single_gene_columns.py / add_spot_depth.py on the server")
dominant = spots[spots["tumor_fraction"] >= CANCER_DOMINANT_THRESHOLD].copy()
dominant["immune_tertile"] = dominant.groupby("patient_id")["immune_count"].transform(
    lambda x: pd.qcut(x, 3, labels=TERTILES)).astype(str)

m, n_boot, seed = CONFIG["min_spots_per_patient"], CONFIG["n_boot"], CONFIG["seed"]
rows = []
for label, column in SCORES.items():
    for tertile in TERTILES:
        group = dominant[dominant["immune_tertile"] == tertile]
        for adjusted, rho in ((False, association.per_patient_rho_pair(group, column, GENE, m)),
                              (True, association.per_patient_partial_rho(group, column, GENE, DEPTH, m))):
            rows.append({"score": label, "immune_tertile": tertile, "depth_adjusted": adjusted,
                         **association.patient_level_summary(rho, n_boot, seed)})
summary = pd.DataFrame(rows)
print(summary.round(3).to_string(index=False))

def depth_rho(group, column):
    return association.per_patient_rho_pair(group, column, "n_genes_detected", m)


by_tertile = {t: dominant[dominant["immune_tertile"] == t] for t in TERTILES}
fmr1_depth = {t: depth_rho(by_tertile[t], GENE) for t in TERTILES}
predicted = {label: [(fmr1_depth[t] * depth_rho(by_tertile[t], column)).mean() for t in TERTILES]
             for label, column in SCORES.items()}
fmr1_depth_summary = pd.DataFrame([association.patient_level_summary(fmr1_depth[t], n_boot, seed) for t in TERTILES],
                                  index=TERTILES)
summary["depth_only_prediction"] = [predicted[r.score][TERTILES.index(r.immune_tertile)] if not r.depth_adjusted
                                    else np.nan for r in summary.itertuples()]
summary.to_csv(ADDITIONAL_SIGNATURES / "fmr1_association_by_immune_tertile.csv", index=False)
print("depth-only prediction of the plain rho:", {k: np.round(v, 3).tolist() for k, v in predicted.items()})
print("rho(FMR1, genes detected):", fmr1_depth_summary["mean_rho"].round(3).tolist())

fig, axes = plt.subplots(1, len(SCORES) + 1, figsize=(4.0 * (len(SCORES) + 1), 4.2))
x = np.arange(len(TERTILES))
lim = max(summary["ci_high"].max(), -summary["ci_low"].min()) * 1.15
for ax, label in zip(axes, SCORES):
    for adjusted, color, name, shift in ((False, RAW, "plain", -0.06), (True, ADJUSTED, "depth-adjusted", 0.06)):
        part = summary[(summary["score"] == label) & (summary["depth_adjusted"] == adjusted)].set_index("immune_tertile").loc[TERTILES]
        ax.errorbar(x + shift, part["mean_rho"], yerr=[part["mean_rho"] - part["ci_low"], part["ci_high"] - part["mean_rho"]],
                    color=color, marker="o", markersize=7, linewidth=2, capsize=3, markeredgecolor="white",
                    markeredgewidth=1)
        ax.annotate(name, (x[-1] + shift, part["mean_rho"].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.plot(x, predicted[label], color=MUTED, linestyle="--", linewidth=1.5, zorder=1, label="expected from depth alone")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, TERTILES)
    ax.set_xlim(-0.4, len(TERTILES) - 0.1)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("immune count tertile (within patient)", color=INK)
    ax.set_title(f"{label} vs FMR1", color=INK, fontsize=11)
    association._style(ax)
axes[0].set_ylabel("mean per-patient Spearman ρ (95% CI)", color=INK)
for ax in axes[:-1]:
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=MUTED)

ax = axes[-1]
f = fmr1_depth_summary
ax.errorbar(x, f["mean_rho"], yerr=[f["mean_rho"] - f["ci_low"], f["ci_high"] - f["mean_rho"]], color=MUTED,
            marker="o", markersize=7, linewidth=2, capsize=3, markeredgecolor="white", markeredgewidth=1)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set_xticks(x, TERTILES)
ax.set_xlim(-0.4, len(TERTILES) - 0.4)
ax.set_ylim(0, f["ci_high"].max() * 1.2)
ax.set_xlabel("immune count tertile (within patient)", color=INK)
ax.set_ylabel("mean per-patient ρ(FMR1, genes detected)", color=INK)
ax.set_title("FMR1 vs spot depth", color=INK, fontsize=11)
association._style(ax)

fig.suptitle(f"Association with FMR1 by immune count, cancer-dominant spots of {dominant['patient_id'].nunique()} patients",
             color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(ADDITIONAL_SIGNATURES_PLOTS / "fmr1_association_by_immune_tertile.png", dpi=200)
plt.close(fig)
print("plot in", ADDITIONAL_SIGNATURES_PLOTS)
