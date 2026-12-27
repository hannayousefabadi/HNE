"""src/hne/signature_scoring/scoring.py

The two scoring methods in testing, per spot, on the log1p-CPM layer (log_norm_count):
- module score: mean of the set's genes minus the mean of control genes drawn from the same expression bins
  (scanpy.tl.score_genes, Seurat's AddModuleScore). Bins come from the spots passed in.
- up - down: module score of the up genes minus module score of the down genes.
Columns per set: "{set}_up_module", and for a set with a down list also "{set}_down_module" and "{set}_updown".
"""
import anndata as ad
import pandas as pd
import scanpy as sc


def module_score(expr: ad.AnnData, genes: list[str], n_bins: int, ctrl_size: int, seed: int) -> pd.Series:
    """Module score per spot of the genes present in `expr`; raises if none is present."""
    present = [g for g in genes if g in expr.var_names]
    if not present:
        raise ValueError(f"none of {genes} is in the h5ad")
    sc.tl.score_genes(expr, present, score_name="_score", n_bins=n_bins, ctrl_size=ctrl_size,
                      random_state=seed, use_raw=False)
    return expr.obs.pop("_score").astype(float)


def score_gene_sets(vis: ad.AnnData, gene_sets: dict, n_bins: int, ctrl_size: int, seed: int):
    """Scores of every set for every spot of `vis`, and the gene coverage ("present/listed") of each list."""
    expr = ad.AnnData(X=vis.layers["log_norm_count"], obs=pd.DataFrame(index=vis.obs_names),
                      var=pd.DataFrame(index=vis.var_names))
    scores, coverage = pd.DataFrame(index=vis.obs_names), {}
    for name, gene_set in gene_sets.items():
        for direction in ("up", "down"):
            genes = gene_set[direction]
            if not genes:
                continue
            scores[f"{name}_{direction}_module"] = module_score(expr, genes, n_bins, ctrl_size, seed)
            coverage[f"{name}_{direction}"] = f"{sum(g in expr.var_names for g in genes)}/{len(genes)}"
        if gene_set["down"]:
            scores[f"{name}_updown"] = scores[f"{name}_up_module"] - scores[f"{name}_down_module"]
    return scores, coverage
