# HNE

Predict tumor pathway activity in lung cancer directly from H&E histology. Matched Visium spatial transcriptomics supplies the ground truth: each slide is cut into ~1 mm² tumor tiles, each tile gets a score for 5 pathway signatures (FMRP, Cell_cycle, YAP, WNT, EMT), and a model learns to predict those scores from foundation-model embeddings of the tile image.

## Pipeline

Each stage reads the previous stage's outputs from disk.

| Stage | Run | Logic | Output |
|---|---|---|---|
| Cohort inventory | `scripts/cohort_inventory/cohort_inventory.py` | — | `results/cohort_metadata/cohort_manifest.json` (patient IDs, H&E map, CytAssist map) |
| Preprocessing | `scripts/preprocessing/preprocess_cohort.py` | `src/hne/preprocessing/`, `src/hne/preprocessing_qc/` | `tiles/`, `tile_signature_matrix/`, `qc_reports/preprocessing_qc/` |
| Feature extraction | `scripts/feature_extraction/run_phikon_extractor.py` | `src/hne/feature_extraction/` | `feature_sets/phikon_v2_features/*.npy` |
| Phase 1 baseline | `scripts/model_train/phase1/train_phase1_ridge.py` | `src/hne/models/` | `results/phase1_ridge/` |
| Phase 2 ABMIL | `scripts/model_train/phase2/train_phase2_abmil.py` | `src/hne/models/abmil.py`, `src/hne/models/torch_cv.py` | `results/phase2_abmil/` |
| Registration audit | `scripts/audit/` | `src/hne/feature_extraction/registration_audit.py` | `results/registration_audit/` |
| Additional signatures (branch `additional-signatures`) | `scripts/additional_signatures/` (run in the order in the note) | `src/hne/additional_signatures/` | `results/additional_signatures/` |
| Signature scoring (branch `additional-signatures`, exploratory) | `scripts/signature_scoring/` (`score_spots.py` server, `check_depth.py` local) | `src/hne/signature_scoring/`, gene lists in `gene_sets/*.json` | `results/signature_scoring/` |

- **Preprocessing**: tumor fraction from deconvolution, Bayesian tile purity, tumor-tile filter, per-spot ssGSEA scores, tile-level means, top-quartile binary calls. Every patient gets a QC verdict (`OK` / `REVIEW` / `EXCLUDE`).
- **Feature extraction**: each tile is split into 112 µm sub-patches, embedded with Phikon-v2 (1024-d CLS token), and mean-pooled to one vector per tile. Runs in a fresh worker process per group of patients and resumes per tile.
- **Phase 1 baseline**: ridge regression per signature, evaluated with nested grouped (by patient) cross-validation and patient-level statistics (`src/hne/models/ridge_cv.py`, `src/hne/models/evaluation.py`).
- **Phase 2 ABMIL**: gated attention multiple instance learning over unpooled patch bags with distributional head (mu, sigma), evaluated via modular grouped nested CV (`src/hne/models/torch_cv.py`).

## Conventions

- `src/hne/` holds importable logic; `scripts/` holds the entry points you actually run. Scripts take their settings from a `CONFIG` dict at the top of the file, not from CLI flags.
- Paths come from `src/hne/core/paths.py` and `src/hne/core/config.py`. Do not hardcode output directories.
- Preprocessing thresholds live in one place: `PREPROCESSING_CONFIG` in `src/hne/preprocessing/preprocessing_config.py`.
- Raw data is read from S3 through `S3DataLoader` (`src/hne/core/s3_io.py`). Bucket names and prefixes come from `.env`.
- `tests/` contains ad-hoc debug scripts, not a test suite.

- Commit messages: `type(scope): short summary`, e.g. `fix(patent-triage): ...`.
  - commit structure:
    <type>(<scope>): <description>

    Types:
    - feat: new feature
    - fix: bug fix
    - docs: documentation only
    - style: formatting, missing semicolons, etc (no code change)
    - refactor: code change that neither fixes bug nor adds feature
    - test: adding tests
    - chore: maintenance (dependencies, config, etc)
    

#### Git Commit Guidelines
- Never add "Co-Authored-By" lines to commits.

## Things that bite

- **Current data**: `tile_signature_matrix/` (92 patients, 3,005 tiles of 1 mm) and `feature_sets/phikon_v2_features/` (2,993 files) come from the full-resolution H&E. `results/phase1_ridge/` is the Phase 1 baseline on them.
- Gene symbols in the h5ad are older names: `TAZ` is tafazzin, and YAP's partner TAZ is `WWTR1`. Check every symbol of a gene list is the intended gene. YAP scores in `tile_signature_matrix/` and the Phase 1/2 results were made with tafazzin until preprocessing is rerun.
- Images come from `load_he_slide()` only (`{processed}/{PROCESSED_VERSION}/converted_he/`, filenames in the manifest's `he_map`). `load_cytassist_slide()` and `cytassist_image_prefix` are for the audit; never crop tiles or patches from a CytAssist image.
- The H&E image and the Space Ranger output must come from the same pipeline version folder. `PROCESSED_VERSION` in `src/hne/core/config.py` is the one place it is set.
- Fullres coordinates are never rescaled to fit an image. If tiles do not fit inside the opened slide, the image is wrong.
- Physical scale comes from the H&E scan's own metadata (`slide_um_per_px`), nowhere else. Never derive pixel size from `spot_diameter_fullres`, and never use a Space Ranger scale factor to place tiles or patches.
- A tile is `tile_id = "{row}-{col}"` in CSVs and feature filenames, but its PNG is named `tile_r{row}_c{col}.png`.
- A signature that could not be scored is `NaN`, never `0.0`. The Phase 1 loader drops any tile with a `NaN` target.
- Signature-scoring gene lists are candidates in `gene_sets/*.json`, not code. Never hardcode a gene list in `src/hne/signature_scoring/`.
- Splits and CV folds are by `patient_id`. Never split by tile. Feature and target scaling statistics come from training folds only.
- Statistics count patients, not tiles: CIs from a patient-level bootstrap, p-values from patient-level permutation. Never report a tile-level p-value.
- Data that influenced a choice (epoch, hyperparameter, model) cannot report that choice's result. Do not edit a `CONFIG` and rerun to improve a reported number.
- Scripts fail loudly on a missing input. No fallback values.
- Treatment-naive status comes from the `Clinical/` forms of `RAW_DATA_PREFIX`, never from patient ids. HLA-A/B/C are not on the Visium probe panel, so they are never in the h5ad.
- Patients lost in preprocessing are the `EXCLUDE` verdicts in `qc_summary.csv` plus the `Failed patients` list in the cohort log. Patients that crash never reach the QC summary.

## After changing code

- Apply the `update-docs` skill: bring the affected `review/` note, and `README.md` or this file if needed, in line with the change.
- Apply the `update-graphify` skill: run `graphify update .` to refresh the code graph in `graphify-out/`.

## Deeper notes

`review/` has one design-notes file per pipeline stage (decisions, thresholds, alternatives, future plans). Read the relevant one before changing a stage. The directory exists only locally.

`review/` and `graphify-out/` must stay in `.gitignore`. Never commit either, and never remove them from it.

- `review/00_preprocessing_pipeline.md`
- `review/01_feature_extraction_pipeline.md`
- `review/04_phase1_ridge_baseline.md`
- `review/04_phase2_abmil.md`
- `review/05_signature_scoring_methods.md` (scoring methods, depth)
- `review/06_registration_audit.md`
- `review/07_additional_signatures.md`
- `review/plan_decisions.md` (decisions and evaluation rules for all phases)
- `review/00_glossary.md` (project vocabulary)
- `review/Privé et partagé/` (export of the MOSAIC Data Science wiki: how the cohort's data was produced)
