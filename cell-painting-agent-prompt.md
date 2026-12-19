# Coding Agent Brief — Enamine Cell Painting Hackathon Starter Kit

**Version:** 0.1 — pre-briefing, 16 December 2026  
**Event:** Winter Omics Hackathon, Kyiv, 19–20 December 2026  
**Challenge:** Enamine — determine the effects of chemical compounds on cells using Cell Painting data.

> This is a living implementation brief, not the official challenge specification. The detailed task, dataset, labels, permitted external resources, submission format, and evaluation metric are not yet known. Do not invent them. Build reusable infrastructure now; adapt it after the briefing. Future user instructions and the official challenge document override assumptions in this file.

## 1. Mission and working mode

Act as a senior Python/ML engineer with experience in scientific machine learning, morphological profiling, and reproducible computational research.

Prepare a **working local Git repository** for a four-person interdisciplinary hackathon team: a Python backend engineer, a junior ML/Data Science contributor, and two biomedical/cell biology contributors. The repository should allow independent experiments to be combined rapidly into a final end-to-end pipeline.

The priority is *working, tested, small components*, not a speculative production platform. Implement a minimal but useful CPU-first workflow before adding sophistication. The team will have roughly two hackathon days.

Work directly in the user's local repository. First inspect the current directory, existing files, AGENTS.md, Git status, OS, architecture, Python and package-manager availability. Preserve existing work; never silently reset Git, overwrite user changes, or initialize a nested repository. If the directory is empty, initialize a project there. Do not push remotely, expose datasets, or send data to external APIs unless explicitly authorized.

Provide a short implementation plan, then implement and test it rather than merely describing it. Take reasonable reversible decisions independently. Record decisions, assumptions, blockers, and remaining work in docs. If a dependency or resource fails, keep a runnable fallback and report the failure honestly.

## 2. What we know vs. what we do not know

Cell Painting uses multichannel fluorescence microscopy to quantify morphological phenotypes after perturbations. Typically the processing chain is:

    microscopy images
      -> classical feature extraction OR pretrained image encoder
      -> cell/image/well-level profiles
      -> QC, aggregation, normalization, feature selection
      -> replicate/condition-level profiles
      -> downstream analysis and evaluation

Possible downstream objectives (NOT confirmed):
- Activity detection: distinguish morphologically active conditions from negative controls.
- Replicate retrieval: retrieve independent repeats of the same compound/condition.
- Compound similarity / nearest-neighbor search.
- Mechanism-of-action (MoA) prediction, only if labels are supplied.
- Regression or multilabel prediction, only if the official target requires it.
- Exploratory clustering, visualization and biological interpretation.

Possible inputs: CSV/Parquet profiles, single-cell features, well-level profiles, precomputed embeddings, raw TIFF/OME-TIFF images, plate map metadata, labels, dose, time, cell line, SMILES. Never assume all these exist. No label should be fabricated for real data. A morphology pattern is not proof of a molecular target, therapeutic efficacy, or safety.

Create docs/challenge.md with a clearly marked pending briefing section for official objective, allowed training data, metric, split/submission, data license, resources, labels and deadlines. Keep this separate from general engineering instructions. Do not hardcode an anticipated target.

## 3. Architectural principles

- Each stage is independently callable from Python, testable, with explicit inputs, outputs, and parameters.
- Use typed Python at module boundaries and lightweight dataclasses or Pydantic for configuration. Prefer straightforward pure functions plus fit/transform objects for learned preprocessing. Avoid a custom framework or deep class hierarchy.
- Keep analysis code out of notebooks; notebooks call package functions and illustrate results.
- Different workflows share data contracts, preprocessing, metrics and artifacts. Do not couple the code to a single dataset or algorithm.
- Use simple YAML configuration for stage choices and paths, validated at startup. No dynamic arbitrary code execution through configuration.
- Allow a stage to be omitted (e.g. input already at well level), or swapped (e.g. standard scaling vs control MAD). Detect incompatible stage ordering and profile levels explicitly.
- Separate metadata, targets, and numeric features. Never feed arbitrary numeric metadata or identifiers into models automatically.
- Use disk artifacts (Parquet, JSON, PNG and local model files) to exchange results; no database or queue required.
- Each experiment should record data fingerprint, resolved config, seed, split, feature list, package versions, metrics and runtime; persist useful intermediate artifacts and support rerunning individual stages without rerunning everything.
- Prefer CPU compatibility and Apple Silicon/macOS compatibility as well as Linux. Don't require CUDA or a GPU. Avoid heavyweight dependencies in the default setup.
- Keep private data local; don't put input data, downloaded weights, model artifacts, credentials or large files into Git.
- Do not use LLM generation to invent scientific interpretations or results. Optional explanations must be clearly labeled hypotheses and reviewed by domain experts.

## 4. Proposed repository structure

Adapt to existing conventions if needed; keep equivalent responsibilities. Do not create dozens of empty placeholder files.

    cell-painting-hackathon/
    ├── README.md
    ├── AGENTS.md             # concise repo-specific conventions; preserve existing instructions
    ├── pyproject.toml
    ├── uv.lock
    ├── .gitignore
    ├── configs/
    │   ├── synthetic.yaml
    │   ├── retrieval.yaml
    │   ├── classification.yaml
    │   └── external.example.yaml
    ├── src/cellpainting/
    │   ├── __init__.py
    │   ├── cli.py
    │   ├── config.py
    │   ├── contracts.py
    │   ├── data/
    │   │   ├── io.py
    │   │   ├── adapters.py
    │   │   ├── validation.py
    │   │   └── synthetic.py
    │   ├── preprocessing/
    │   │   ├── qc.py
    │   │   ├── aggregate.py
    │   │   ├── normalize.py
    │   │   ├── select.py
    │   │   └── batch.py
    │   ├── analysis/
    │   │   ├── similarity.py
    │   │   ├── activity.py
    │   │   └── reduction.py
    │   ├── models/
    │   │   ├── baseline.py
    │   │   └── training.py
    │   ├── evaluation/
    │   │   ├── splits.py
    │   │   ├── retrieval.py
    │   │   └── classification.py
    │   ├── reporting/
    │   │   ├── plots.py
    │   │   └── report.py
    │   └── workflows/
    │       ├── preprocess.py
    │       ├── profile_retrieval.py
    │       └── supervised.py
    ├── notebooks/
    │   ├── 01_data_exploration.ipynb
    │   └── 02_baseline_experiments.ipynb
    ├── tests/
    ├── docs/
    │   ├── challenge.md
    │   ├── data_contract.md
    │   ├── methods.md
    │   ├── resources.md
    │   ├── experiments.md
    │   └── hackathon_runbook.md
    ├── data/
    │   ├── raw/             # ignored
    │   ├── external/        # ignored
    │   └── processed/       # ignored
    └── runs/                # ignored

## 5. Runtime and dependencies

Use Python 3.11 if compatible with all required dependencies; otherwise document a tested alternative. Use uv for environment and lockfile. Pin actual resolved versions with uv.lock rather than guessing version numbers. Prefer the standard library plus:

- Core: numpy, pandas, scipy, scikit-learn, pyarrow, PyYAML (or equivalent), typer (or argparse), matplotlib, seaborn.
- Domain: pycytominer as an integration or optional extra if compatibility is difficult; copairs as optional evaluation cross-check.
- ML: catboost, umap-learn as optional extras if not needed for core smoke tests.
- Development: pytest, ruff; JupyterLab / ipykernel for exploration.
- Optional later: shap, plotly, streamlit, rdkit, torch, tifffile, specific Cell Painting image models.

Use documented APIs from installed versions. Inspect actual signatures and verify them through tiny integration tests. Avoid unnecessary package installs, global environment changes, conflicting dependency pins or bundled weights. Do not run remote code from model repositories without reviewing it and checking licenses. No automatic bulk downloads.

## 6. Canonical data contract

Represent one level of morphological profiles as a validated table and explicit schema (e.g. ProfileTable containing df, feature_cols, metadata_cols, target_cols, level). Each row corresponds to a single cell, image/field, well, or consensus condition; no mixing of levels within a table.

Canonical metadata names (map via config; do NOT require all optional columns):

| Column | Meaning |
| --- | --- |
| sample_id | unique stable observation ID |
| compound_id | compound identifier; null allowed only when appropriate |
| condition_id | perturbation condition; may include dose, time, cell line |
| plate_id | experimental plate |
| well_id | position within plate |
| batch_id | experimental batch, if available |
| replicate_id | repeat identifier, if available |
| control_type | negative / positive / treatment / unknown |
| dose, dose_unit | concentration and units, if available |
| cell_line, timepoint | optional assay context |
| cell_id, image_id | optional upstream row identifiers |
| moa | optional target label, not a feature |
| smiles | optional chemical structure, not a numeric morphology feature |

Use explicit column mappings compatible with CellProfiler/Pycytominer names such as Metadata_Plate and Metadata_Well. Preserve original identifiers and unmapped metadata; write mapping provenance. Recognize trusted feature prefixes (Cells_, Nuclei_, Cytoplasm_) or explicit configured lists; support arbitrary embedding column names via config. Reject ambiguous numeric columns or ask for mapping. Preserve row alignment across operations. Detect duplicate IDs, incorrect types, all-missing columns, Inf, impossible grouping, missing join keys and metadata join fan-out. Fail with intelligible errors.

Input adapter for CSV / CSV.GZ / Parquet and optional separate plate-map labels; do not infer labels from filename. Include inspect command: shape, schema, missing values, feature count, control counts by plate, group counts, duplicate identifiers, labels/dose distribution if present, data level. Data profiling must not mutate raw files.

## 7. Priority P0 — runnable local baseline

Implement these stages first and demonstrate them on reproducible synthetic data.

### 7.1 Synthetic fixture and training dataset

Generate a deterministic synthetic well-level morphology dataset with seed, configurable sample sizes (default approximately 100 compounds, 5 artificial classes, 4 batches, 3 repeats per compound per batch, 20 negative-control wells per batch, 200 features). A well-level row represents an aggregated observation, not a single cell. Assign unique plate/well/sample identifiers with sufficient well capacity (multiple plates if needed); use unambiguous compound-condition and replicate IDs. Add independent biological class and compound effects, batch/plate offsets, noise, correlated and low-information features, controlled missingness and outliers. Keep all classes represented across batches. Negative controls have no introduced compound effect but retain technical variability. Do not introduce unrelated real compound names or claim biologically realistic effect magnitudes.

Add a small single-cell fixture to test aggregation and a deterministic toy retrieval fixture with known answers. Record generator parameters and mark synthetic datasets/metrics prominently. Provide a no-network offline smoke test. Ensure synthetic profiles do not accidentally encode target in IDs supplied as features.

### 7.2 QC, aggregation and preprocessing

- QC summaries: missingness, non-finite values, feature variance, control counts, failed rows, outliers, grouping completeness and replicate availability. Report flags separately; do not silently remove rows or biological extremes.
- For single-cell data: aggregate per unique plate/well (include required source/condition keys), median by default, configurable mean and cell count. Validate that all static metadata within a group are consistent. Keep a per-well count for QC, not automatically as a model feature.
- For well-level data: skip aggregation. Do not collapse replicates until replicate-retrieval metrics have been evaluated.
- Normalization strategies: none, train-fitted StandardScaler, robust scaling, and configurable per-plate negative-control median/MAD normalization. Explicitly state MAD scaling convention (raw MAD or consistency-scaled); validate against the library if using pycytominer. Handle zero MAD, too few controls and unseen plates via a documented configurable policy (fail clearly, drop unstable features, or approved train-fitted fallback). Record which policy was used. Fit on legitimate reference data only.
- Missing values: explicit handling, train-fitted imputation where appropriate; exclude columns when configured thresholds are breached. Define behavior for entirely missing features in new data.
- Feature selection: remove low-variance/constant, excessively missing and strongly redundant correlated features. Fit and persist selection on train/allowed reference only. Preserve feature ordering and names; avoid using test labels or global supervised ranking. Report number retained/dropped and reasons.
- Implement optional pycytominer adapter for relevant stages; compare tiny fixtures with equivalent local baseline when appropriate. Avoid unnecessary conversion cycles.
- Assess batch effects using PCA plots colored separately by batch and biological condition, plus retrieval results split by within-/cross-batch. Implement simple control normalization before any advanced correction. Treat Harmony/whitening as opt-in experiments only; don't equate batch mixing with biological fidelity.
- Consensus profiles (median or mean across replicates for a condition) are optional downstream outputs, not a prerequisite for retrieval evaluation.

### 7.3 Leakage-aware split and evaluation protocol

This is mandatory and must influence the architecture.

For supervised unseen-compound prediction, create split assignments BEFORE fitting learned preprocessing. Use group=compound_id and GroupKFold or StratifiedGroupKFold if feasible. Nested or held-out group validation for hyperparameter selection; keep final test untouched. All doses and repeats of a held-out compound stay outside train. If official task is generalization to unseen scaffolds/batches/labs, use the relevant split instead. Validate actual group disjointness and class coverage; fail or report unscorable classes rather than silently changing protocol.

Imputers, feature selectors, PCA, learned scalers, models and thresholds must be fitted only to allowed training/reference data, repeated per fold. When a held-out plate contains negative controls and the intended inference scenario explicitly permits using them, control-only per-plate calibration is acceptable; document this as an inference assumption. Otherwise use approved train-fitted fallback or reject data. Never use held-out treatment distributions to fit transforms unless the official protocol explicitly authorizes transductive preprocessing, then report that separately. Distinguish unsupervised exploratory plots from inductive evaluation.

Metadata IDs, labels, batch IDs and plate/well positions MUST NOT be used as predictive features by default. Keep split files with sample_id and group assignment; prove no group overlap in tests. Avoid learning a compound identity through duplicates, nor optimizing on final test.

### 7.4 Retrieval and activity baseline

Implement:
- Cosine similarity and optional Pearson/Euclidean metrics on numeric profiles. Reject/report invalid zero vectors and NaNs. Compute top-k with deterministic tie-breaking, self-match exclusion and optionally chunked/bounded-memory processing for large datasets; do not create huge all-pairs matrices by default.
- Replicate retrieval: relevant candidates share condition_id (or configured label). Exclude self and offer cross-plate/cross-batch candidates; compute Precision@k, Recall@k, mean average precision (mAP) with clearly documented definitions, denominator, exclusions, tie treatment and eligible query count. Skip no-positive queries with reported counts instead of inflating/deflating metrics silently.
- Compound neighbors: for novel-compound comparison exclude the same compound (when appropriate); output IDs, distances, condition/dose info and known labels if present. Do not confuse replicate retrieval with MoA retrieval.
- Optional Percent Replicating baseline: compute within-condition median pair similarity and compare with a prespecified empirical null of nonmatching conditions, matched on relevant experimental factors (e.g. dose, plate policy, group size). Default configurable 95th percentile, seeded sampling, minimum replicate requirements, eligible denominator, and report uncertainty/limitations. If insufficient samples, report unsupported; do not call a generic similarity score the canonical Percent Replicating metric.
- Activity baseline: control-distance ranking (e.g. robust normalized L2 or regularized Mahalanobis if enough reference samples), with a control-calibrated threshold if justified. Report as morphological deviation score, not toxicity or efficacy. If no activity labels, do not report AUROC/AUPRC. Evaluate reproducibility and dependence on batch/dose alongside scores.
- Metrics and results tables in machine-readable and human-readable formats.

### 7.5 Supervised baseline (requires labels)

Support a configured classification target only when valid labels are present. Start with DummyClassifier and LogisticRegression; add KNN and CatBoost (or RandomForest if CatBoost is unavailable). Do not tune aggressively. Include group-disjoint validation, predictions with IDs, per-class support, Macro F1, balanced accuracy, confusion matrix, and class-aware AUPRC when appropriate. Persist one reproducible best *validation* model and one final holdout evaluation, clearly labeling synthetic metrics. Handle imbalance and missing labels; do not assign arbitrary unknown as a biological class. Respect official metrics when provided.

Keep model interface fit/predict/predict_proba (if supported) plus serialize/load and training metadata, not tied to a single algorithm. Store fitted transforms with models and support inference on external profiles using the exact saved feature columns. Load only trusted local serialized artifacts. Multilabel and regression are extensions, not required before briefing.

### 7.6 Reporting and exploratory notebooks

Create plots for missingness, feature distributions, data/control counts, PCA colored separately by batch/condition/label, explained variance, retrieval metric comparison and confusion matrix where relevant. Add UMAP if installed (fixed seed; don't measure official similarity exclusively on 2D projection). Clearly label plots synthetic vs real and exploratory vs held-out. Provide a report.md or HTML summary with experiment config, data source, QC outcomes, validation strategy, metrics and limitations. For interpretability, preserve human-readable feature names; group by cellular compartment/type if known. Use feature importance/SHAP later only as model explanations, never as causal biological evidence.

## 8. Priority P1 — real data and interchangeable adapters

After P0 works, implement a small real-data path using an openly available *verified* morphology-profile dataset if accessible. Prefer ready well-level data; avoid raw image downloads. Good candidates:
- Ewald Lab training: https://github.com/ewald-lab/2025_CellPainting_Training
- LINCS Cell Painting: https://github.com/broadinstitute/lincs-cell-painting
- JUMP retrieval instructions: https://broadinstitute.github.io/jump_hub/howto/notebooks/11_retrieve_profiles.html
- Cell Painting Gallery: https://github.com/broadinstitute/cellpainting-gallery

Check actual files, sizes, licenses, metadata, labels and download mechanics before choosing. Do not invent CSV URLs or claim a successful import based on README alone. Use a small selected subset or locally supplied path; user approval before large (>100 MB by default) downloads. Respect permissions and organizer rules on external data. Write manifest with source URL, retrieval date, license/terms, subset rationale and checksum. Keep licenses for code and weights distinct. If network unavailable, provide exact documented retrieval instructions and demonstrate same adapter on offline fixtures; explicitly state real data has not been tested.

Prepare optional integration boundaries (not fake implementations):
- ImageFeatureExtractor -> ProfileTable: CellProfiler import/execution or an external pretrained encoder, preserving image-to-well/metadata provenance, channels, modality and aggregation level.
- ChemistryFeatureExtractor -> ID-aligned RDKit fingerprints when validated SMILES are provided; chemistry-only vs morphology-only vs combined baseline, and scaffold-aware validation if official goal involves novel chemical structures.
- Additional metrics/split adapters that can accept the official challenge metric or organizer-provided splits without modification of upstream processing.

Do not install or train image foundation models by default. If images are provided, check actual channels, image formats, scales, GPU availability and licenses. Compare classical features to verified pretrained encoder embeddings only when feasible, and benchmark a tiny sample first. Avoid overselling a generic embedding model as a pretrained MoA predictor.

## 9. Configuration and CLI

Implement documented runnable commands. Names below are proposed public interface; change only if README and tests match actual implementation.

    uv sync
    uv run cellpainting --help
    uv run cellpainting generate --config configs/synthetic.yaml
    uv run cellpainting inspect --input data/raw/synthetic.parquet --config configs/synthetic.yaml
    uv run cellpainting run --config configs/retrieval.yaml
    uv run cellpainting run --config configs/classification.yaml
    uv run pytest -q
    uv run ruff check .

Allow Python function-level composition and separate CLI steps (inspect, preprocess, retrieve, train/evaluate, predict as implemented). Include a quick one-command offline smoke workflow or script that creates a small dataset and completes baseline runs. Config examples should expose paths, level, metadata mapping, feature list/prefixes, label/group columns, control values, preprocessing choices and fit scope, task, metrics, split, seed, output directory and optional model parameters. Support relative project paths without hardcoded user machine paths. Config must not assume official data fields.

For reruns, write into unique run directories or explicitly refuse overwrite unless requested. Store processed data, splits, model/transform artifacts, predictions, metrics JSON, plots, config snapshot and provenance. Do not silently reuse stale results with changed dataset/config. Run command exits nonzero with useful error when requirements are unmet.

## 10. Tests and Definition of Done (P0 gate)

Implement unit tests with deterministic small fixtures for:
- CSV/Parquet read and schema validation, metadata join cardinality, unique IDs and feature exclusion.
- Synthetic generation reproducibility and correct groups/control counts.
- Aggregation correctness and level bypass.
- Control-based normalization on known numeric values, zero MAD, insufficient controls, absent controls at inference, and preservation of row order.
- Feature selection, missing-value policies, retained feature order across fit/transform, and unseen data not modifying fitted parameters.
- Group-disjoint splits and preprocessing fitted on train only (e.g. alter held-out features and confirm fitted transform unchanged where no authorized control calibration is used).
- Cosine retrieval known answers, self-exclusion, cross-batch filters, no-positive queries and mAP calculation.
- Classification smoke test with known synthetic labels; classification must skip/fail gracefully without labels.
- CLI end-to-end smoke with temporary directory, expected artifacts, no network.

Run tests, lint, and actual smoke workflows in clean/local environment. Document commands, observed results, elapsed time and any failures/skips; never claim tests passed without running them. Do not hardcode a desired benchmark accuracy. Ensure generated artifacts don't enter Git. README must explain how to start, how to add a real dataset, how to run a single component, where outputs are, and how each team member can contribute.

Minimum acceptance:
1. Repository installs with documented instructions or has a transparent tested fallback.
2. Offline synthetic dataset generation and at least retrieval + simple supervised baseline execute end-to-end.
3. Outputs include schema/QC, split verification, plots, metrics, neighbors/predictions and provenance.
4. Each pipeline stage is independently callable and at least two alternative model or preprocessing choices are supported.
5. Tests cover correctness and leakage; failures/limitations are honestly documented.
6. New datasets can be mapped through configuration without rewriting algorithms.
7. No unnecessary backend service, database, deployment, huge download, GPU, or proprietary data required.

## 11. Priority P2 — extensions only after briefing or spare time

- Robust batch correction / sphering with rigorous preservation-of-signal evaluation.
- CellProfiler integration or pretrained image encoder (OpenPhenom, Cell-DINO, uniDINO, DeepProfiler).
- RDKit and scaffold-aware models.
- Additional methods (CatBoost tuning, multilabel classification, regression, anomaly detection) only when aligned to official objectives.
- Streamlit visualization for domain review, with local input/output, no web publishing by default.
- SHAP or grouped feature explanations and a concise scientific report.
- FastAPI only if explicitly needed for final delivery. No microservices, PostgreSQL, Redis, Temporal, Kubernetes, or elaborate frontend by default.

## 12. References to verify and use as needed

Check up-to-date source docs and installed signatures; cite exact methods/resources in docs rather than copying papers. These are starting points, not mandatory dependencies.

- CellProfiler: https://cellprofiler.org/
- Pycytominer: https://github.com/cytomining/pycytominer
- Cytomining tools (CytoTable, QC, copairs, etc.): https://cytomining.github.io/tools/
- CatBoost: https://catboost.ai/docs/en/
- Cell Health reference implementation: https://github.com/broadinstitute/cell-health
- Cell Painting evaluation with Cell-DINO: https://github.com/CaicedoLab/cell-painting-devbench
- OpenPhenom: https://huggingface.co/recursionpharma/OpenPhenom
- uniDINO: https://github.com/Bayer-Group/uniDINO — check noncommercial weights restrictions separately from code license
- RDKit: https://rdkit.org/docs/GettingStartedInPython.html
- Bray et al., Cell Painting protocol (2016): https://doi.org/10.1038/nprot.2016.105
- Caicedo et al., data-analysis strategies for image-based cell profiling (2017): https://doi.org/10.1038/nmeth.4397
- Cell Painting Gallery (2024): https://www.nature.com/articles/s41592-024-02399-z
- Evaluating batch correction methods (2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11297288/

## 13. Team handoff and briefing checklist

Write docs/hackathon_runbook.md: how to clone/setup, start a run, add a stage, compare runs and divide responsibilities. Suggested ownership: engineer — contracts/orchestration/integrations; DS — EDA, evaluation, models; biomedical collaborators — domain checks, QC/biology hypotheses, interpretation, assay context and scientific limitations. Not fixed roles.

Questions to resolve at briefing:
- Exact goal, prediction unit, ground truth, deliverables and ranking metric?
- Which profile level and data format? Size, labels, controls, dose/time, plate/batch metadata?
- What defines a replicate? How was the experimental setup organized?
- Official train/test split or hidden evaluation? Is test-plate control calibration allowed?
- Are external data, pretrained weights or online tools permitted? Any confidentiality restrictions?
- Are compute/GPU resources available? Submission deadline and format?
- What constitutes a scientifically convincing result beyond metric performance?

After implementing, return a concise handoff: actual repo path, implemented modules, decisions, commands that ran, test and smoke results, useful example outputs, known issues, P1/P2 backlog and the smallest next change once official requirements arrive. Keep challenge-specific assumptions editable in docs/challenge.md and config. Do not pretend to have built a finished Enamine solution before seeing their official task.

## 14. Briefing amendment area (append here)

- Official brief: PENDING
- Data manifest/schema: PENDING
- Prediction target / output: PENDING
- Validation / evaluation rules: PENDING
- External resources permission: PENDING
- Submission contract: PENDING
- Overrides to this prompt: PENDING
