"""src/hne/signature_scoring/spots.py

Per-spot context for the scores: tile of each spot (the main pipeline's grid), whether that tile is one of the
patient's tumor tiles in tile_signature_matrix/, tumor fraction and depth.
"""
import numpy as np
import pandas as pd

from hne.preprocessing.tumor_purity import attach_tumor_fraction


def spot_table(vis, positions: pd.DataFrame, tile_matrix: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """One row per in-tissue spot of the h5ad. The tile size is read from the patient's tile matrix, and the grid is
    the floor division of preprocessing.tumor_purity.add_tile_coordinates. Raises if the spot count of any tumor tile
    differs from the matrix's n_spots, i.e. if the grid is not the pipeline's."""
    merged = attach_tumor_fraction(positions, vis, patient_id)[0]
    merged = merged[merged["barcode"].isin(vis.obs_names) &
                    (merged["pxl_col_in_fullres"] >= 0) & (merged["pxl_row_in_fullres"] >= 0)].copy()

    sizes = (tile_matrix["x_max_fullres"] - tile_matrix["x_min_fullres"]).unique()
    if len(sizes) != 1:
        raise ValueError(f"{patient_id}: tile sizes {sizes} in the tile matrix, expected one")
    tile_size = int(sizes[0])
    merged["tile_row"] = (merged["pxl_row_in_fullres"] // tile_size).astype(int)
    merged["tile_col"] = (merged["pxl_col_in_fullres"] // tile_size).astype(int)
    merged["tile_id"] = merged["tile_row"].astype(str) + "-" + merged["tile_col"].astype(str)
    merged["tumor_tile"] = merged["tile_id"].isin(tile_matrix["tile_id"])

    counts = merged[merged["tumor_tile"]].groupby("tile_id").size()
    expected = tile_matrix.set_index("tile_id")["n_spots"]
    if not counts.reindex(expected.index).fillna(0).astype(int).equals(expected.astype(int)):
        raise ValueError(f"{patient_id}: spots per tumor tile differ from tile_signature_matrix, grid mismatch")

    raw = vis[merged["barcode"].to_numpy()].layers["raw_count"]
    merged["total_counts"] = np.asarray(raw.sum(axis=1)).ravel()
    merged["genes_detected"] = np.asarray((raw > 0).sum(axis=1)).ravel()
    columns = ["barcode", "tile_id", "tile_row", "tile_col", "tumor_tile", "tumor_fraction",
               "total_counts", "genes_detected"]
    return merged[columns].set_index("barcode")
