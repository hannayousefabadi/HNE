"""scripts/additional_signatures/plot_surfaces_by_patient.py

Runs locally from the pushed spot tables. The reference-style surface (colour = APM score over an x score and immune
count, log y) drawn once per patient instead of over the pooled spots of all patients, so differences between tumors
cannot make the pattern. Same smoothing as association.plot_surface (association.smoothed_surface, same grid,
bandwidth and minimum support, each relative to the patient's own spots), and no depth adjustment: the x and colour
columns are used exactly as in the pooled surfaces. Each panel has its own colour scale (the patient's 2nd to 98th
APM percentile), so read the pattern inside a panel, not the colours between panels.
x scores: FMR1 expression, the original FMRP score (bulk up set) and the three FMRP up minus down composites
(ssGSEA, as in plot_fmrp_variant_maps.py).
Writes, in results/additional_signatures/plots/:
  surface_by_patient_{APM4,APM12}_by_{FMR1,FMRP,FMRP_bulk,FMRP_all,FMRP_all_noAPM}.png
      one panel per patient, annotated with the plain Spearman rho of x with the APM score over the patient's spots
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from hne.additional_signatures import association
from hne.additional_signatures.analysis_config import CANCER_DOMINANT_THRESHOLD, EXCLUDED_PATIENTS
from hne.additional_signatures.paths import ADDITIONAL_SIGNATURES_PLOTS, NAIVE_PATIENTS_CSV, SPOT_TABLES

CONFIG = {
    "surface_grid": 80,            # same as the pooled surfaces
    "surface_bandwidth": 0.07,
    "surface_min_support": 8.0,
    "colour_percentiles": (2, 98),  # per-panel colour range
}
COMPOSITES = {"bulk": ("FMRP_bulk_up", "FMRP_bulk_down"),
              "all": ("FMRP_all_up", "FMRP_all_down"),
              "all_noAPM": ("FMRP_all_up", "FMRP_all_down_noAPM")}
# file tag -> (column, axis label)
X_SCORES = {"FMR1": ("FMR1_expression", "FMR1 expression (log1p CPM)"),
            "FMRP": ("FMRP_score", "FMRP score (bulk up, ssGSEA)"),
            **{f"FMRP_{kind}": (f"FMRP_{kind}_updown_score", f"FMRP {kind} (up minus down)") for kind in COMPOSITES}}
APM_SCORES = ("APM4", "APM12")
INK, MUTED = association.INK, association.MUTED

patients = association.analysis_patients(NAIVE_PATIENTS_CSV, SPOT_TABLES, EXCLUDED_PATIENTS)
spots = association.load_spot_tables(SPOT_TABLES, patients)
needed = ["immune_count", "FMR1_expression", "FMRP_score", *(f"{apm}_score" for apm in APM_SCORES),
          *{f"{s}_score" for pair in COMPOSITES.values() for s in pair}]
absent = [c for c in needed if c not in spots.columns]
if absent:
    raise KeyError(f"spot tables lack {absent}: run the server extraction scripts and push the tables")
for kind, (up, down) in COMPOSITES.items():
    spots[f"FMRP_{kind}_updown_score"] = spots[f"{up}_score"] - spots[f"{down}_score"]
dominant = spots[spots["tumor_fraction"] >= CANCER_DOMINANT_THRESHOLD]
print(f"{len(dominant):,} cancer-dominant spots of {len(patients)} patients")

ncol = 4
nrow = int(np.ceil(len(patients) / ncol))
for apm in APM_SCORES:
    colour = f"{apm}_score"
    for tag, (x_score, x_label) in X_SCORES.items():
        rho = {p: spearmanr(g[x_score], g[colour]).statistic for p, g in dominant.groupby("patient_id")}
        order = sorted(rho, key=rho.get)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
        for ax, patient in zip(axes.flat, order):
            group = dominant[dominant["patient_id"] == patient]
            xs, ys, surface = association.smoothed_surface(
                group[x_score].to_numpy(), group["immune_count"].to_numpy(), group[colour].to_numpy(),
                CONFIG["surface_grid"], CONFIG["surface_bandwidth"], CONFIG["surface_min_support"])
            vmin, vmax = np.percentile(group[colour], CONFIG["colour_percentiles"])
            mesh = ax.pcolormesh(xs, ys, np.ma.masked_invalid(surface), cmap="inferno", shading="auto",
                                 vmin=vmin, vmax=vmax)
            ax.set_yscale("log")
            ax.set_title(f"{patient} (n = {len(group):,})  ρ {rho[patient]:+.2f}", color=INK, fontsize=9)
            ax.tick_params(colors=MUTED, labelsize=7)
            cbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02)
            cbar.ax.tick_params(colors=MUTED, labelsize=6)
        for ax in axes.flat[len(order):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel(x_label, color=INK, fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel("Immune cell count (200 µm)", color=INK, fontsize=8)
        fig.suptitle(f"{apm} score (colour) over {x_label} and immune count, one tumor per panel\n"
                     f"no depth adjustment; colour scale per panel; ρ: plain Spearman of x with {apm} over the "
                     "patient's spots", color=INK, fontsize=11)
        fig.tight_layout()
        path = ADDITIONAL_SIGNATURES_PLOTS / f"surface_by_patient_{apm}_by_{tag}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"{path.name}: rho median {np.median(list(rho.values())):+.2f}, "
              f"positive in {sum(r > 0 for r in rho.values())}/{len(rho)}")
