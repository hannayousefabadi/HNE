"""src/hne/signature_scoring/gene_sets.py

Candidate gene sets, read from gene_sets/{name}.json at the repo root. No gene list lives in code: adding,
editing or dropping a candidate means editing those files.

File format: {"name": str, "source": str, "up": [symbols], "down": [symbols] or null}. Symbols are the h5ad
names (e.g. WWTR1 for the YAP partner TAZ). "up" / "down" are the genes higher / lower when the pathway is
active; a set without a down list gets no up - down score.
"""
import json

from hne.signature_scoring.paths import GENE_SETS_DIR


def load_gene_set(name: str) -> dict:
    path = GENE_SETS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no gene-set file {path}")
    gene_set = json.loads(path.read_text())
    if gene_set.get("name") != name:
        raise ValueError(f"{path.name}: 'name' is {gene_set.get('name')!r}, expected {name!r}")
    for key in ("source", "up", "down"):
        if key not in gene_set:
            raise KeyError(f"{path.name}: missing key {key!r}")
    up, down = gene_set["up"], gene_set["down"] or []
    if not up:
        raise ValueError(f"{path.name}: empty up list")
    for direction, genes in (("up", up), ("down", down)):
        if len(set(genes)) != len(genes):
            raise ValueError(f"{path.name}: duplicate genes in {direction}")
    if set(up) & set(down):
        raise ValueError(f"{path.name}: genes in both up and down: {sorted(set(up) & set(down))}")
    return gene_set


def load_gene_sets(names: list[str]) -> dict:
    return {name: load_gene_set(name) for name in names}
