"""scripts/additional_signatures/plot_fmr1_vs_fmrp_spots.py

Runs locally from the pushed spot tables. Within-tumor view of the FMRP signature score (FMRP_score, ssGSEA of the
50-gene list = bulk up set) against FMR1 expression (log1p CPM), every cancer-dominant spot of every analysed patient.
Spots without an FMR1 count sit at 0 and are jittered sideways for display only.
Writes:
  plots/fmr1_vs_fmrp_spots_all_patients.png  one panel, all spots, colour = patient (16 colours: read the trend,
                                             not the identity), one binned-median line per patient
  plots/fmr1_vs_fmrp_spots_by_patient.png    one panel per patient, colour = spot depth (total_counts)
  fmr1_vs_fmrp_spots_per_patient.csv         per patient: Spearman rho over all spots, over spots with a count, and
                                             the partial rho controlling for total_counts and n_genes_detected
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hne.additional_signatures import association
from hne.additional_signatures.analysis_config import CANCER_DOMINANT_THRESHOLD, EXCLUDED_PATIENTS
from hne.additional_signatures.paths import (ADDITIONAL_SIGNATURES, ADDITIONAL_SIGNATURES_PLOTS,
                                             NAIVE_PATIENTS_CSV, SPOT_TABLES)

CONFIG = {
    "min_spots_per_patient": 50,   # same as the other FMRP scripts
    "zero_jitter": 0.12,           # sideways spread of the FMR1 = 0 spots, display only
    "n_bins": 6,                   # quantile bins of FMR1 among detected spots, per patient, for the median line
    "seed": 0,
}
SCORE, GENE = "FMRP_score", "FMR1_expression"
DEPTH = ["total_counts", "n_genes_detected"]
INK, MUTED = association.INK, association.MUTED

patients = association.analysis_patients(NAIVE_PATIENTS_CSV, SPOT_TABLES, EXCLUDED_PATIENTS)
spots = association.load_spot_tables(SPOT_TABLES, patients)
absent = [c for c in [SCORE, GENE, *DEPTH] if c not in spots.columns]
if absent:
    raise KeyError(f"spot tables lack {absent}: run add_single_gene_columns.py / add_spot_depth.py on the server")
dominant = spots[spots["tumor_fraction"] >= CANCER_DOMINANT_THRESHOLD].copy()
rng = np.random.default_rng(CONFIG["seed"])
zero = dominant[GENE] == 0
dominant["x"] = dominant[GENE] + np.where(zero, rng.uniform(-1, 1, len(dominant)) * CONFIG["zero_jitter"], 0.0)
print(f"{len(dominant):,} cancer-dominant spots of {len(patients)} patients; FMR1 = 0 in {zero.mean():.1%}")

m = CONFIG["min_spots_per_patient"]
rho = pd.DataFrame({
    "rho_all_spots": association.per_patient_rho_pair(dominant, SCORE, GENE, m),
    "rho_detected_spots": association.per_patient_rho_pair(dominant[~zero], SCORE, GENE, m),
    "partial_rho_all_spots_depth": association.per_patient_partial_rho(dominant, SCORE, GENE, DEPTH, m),
    "rho_score_total_counts": association.per_patient_rho_pair(dominant, SCORE, "total_counts", m),
}).rename_axis("patient_id")
rho["n_spots"] = dominant.groupby("patient_id").size()
rho["share_detected"] = (~zero).groupby(dominant["patient_id"]).mean()
rho.reset_index().to_csv(ADDITIONAL_SIGNATURES / "fmr1_vs_fmrp_spots_per_patient.csv", index=False)
print(rho.round(3).to_string())
order = rho.sort_values("rho_all_spots").index.tolist()

# one panel, colour = patient
colors = dict(zip(order, plt.get_cmap("tab20").colors[:len(order)]))
fig, ax = plt.subplots(figsize=(9.5, 6))
for patient in order:
    group = dominant[dominant["patient_id"] == patient]
    ax.scatter(group["x"], group[SCORE], s=3, alpha=0.25, color=colors[patient], linewidth=0, rasterized=True)
for patient in order:
    group = dominant[dominant["patient_id"] == patient]
    detected = group[group[GENE] > 0]
    bins = pd.qcut(detected[GENE], CONFIG["n_bins"], duplicates="drop")
    line = detected.groupby(bins, observed=True).agg(x=(GENE, "median"), y=(SCORE, "median"))
    xs = [0.0, *line["x"]]
    ys = [group.loc[group[GENE] == 0, SCORE].median(), *line["y"]]
    ax.plot(xs, ys, color=colors[patient], linewidth=1.6, marker="o", markersize=3.5,
            label=f"{patient}  ρ {rho.loc[patient, 'rho_all_spots']:+.2f}")
ax.set_xlabel("FMR1 expression (log1p CPM); 0 = no count, jittered", color=INK)
ax.set_ylabel("FMRP signature score (ssGSEA)", color=INK)
ax.set_title(f"FMRP signature vs FMR1, every cancer-dominant spot of {len(order)} patients\n"
             "lines: per-patient median (FMR1 = 0, then FMR1 quantile bins); ρ: Spearman over the patient's spots",
             color=INK, fontsize=11)
ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), title="patient", title_fontsize=8)
association._style(ax)
fig.tight_layout()
fig.savefig(ADDITIONAL_SIGNATURES_PLOTS / "fmr1_vs_fmrp_spots_all_patients.png", dpi=200)
plt.close(fig)

# one panel per patient, colour = depth
norm = mcolors.LogNorm(dominant["total_counts"].quantile(0.01), dominant["total_counts"].quantile(0.99))
cmap = mcolors.LinearSegmentedColormap.from_list("depth", plt.get_cmap("Blues")(np.linspace(0.25, 1.0, 256)))
ncol = 4
nrow = int(np.ceil(len(order) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow), sharex=True, squeeze=False)
for ax, patient in zip(axes.flat, order):
    group = dominant[dominant["patient_id"] == patient].sort_values("total_counts")
    points = ax.scatter(group["x"], group[SCORE], c=group["total_counts"], cmap=cmap, norm=norm, s=4, linewidth=0,
                        rasterized=True)
    r = rho.loc[patient]
    ax.text(0.97, 0.97, f"ρ all {r['rho_all_spots']:+.2f}\nρ detected {r['rho_detected_spots']:+.2f}\n"
                        f"ρ depth-adj. {r['partial_rho_all_spots_depth']:+.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK)
    ax.set_title(f"{patient} (n = {int(r['n_spots']):,})", color=INK, fontsize=9)
    association._style(ax)
for ax in axes.flat[len(order):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("FMR1 (log1p CPM)", color=INK, fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("FMRP score (ssGSEA)", color=INK, fontsize=8)
fig.suptitle("FMRP signature vs FMR1 within each tumor; colour = spot depth (total counts)", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0, 0.93, 1))
fig.colorbar(points, ax=axes, fraction=0.02, pad=0.01, label="total counts per spot")
fig.savefig(ADDITIONAL_SIGNATURES_PLOTS / "fmr1_vs_fmrp_spots_by_patient.png", dpi=200)
plt.close(fig)
print("plots in", ADDITIONAL_SIGNATURES_PLOTS)
