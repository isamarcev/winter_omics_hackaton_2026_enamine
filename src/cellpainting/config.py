"""Typed configuration.

Every default lives here exactly once. Workflows read attributes off these
dataclasses and never call ``dict.get`` with a fallback, so a default cannot
drift between the loader and the code that uses it. Unknown YAML keys are an
error: a typo must not silently fall back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from cellpainting.exceptions import ConfigError

DEFAULT_FEATURE_PREFIXES: tuple[str, ...] = ("Cells_", "Nuclei_", "Cytoplasm_")
NORMALIZATION_STRATEGIES: frozenset[str] = frozenset({"none", "standard", "robust", "control_mad"})
NORMALIZATION_SCOPES: frozenset[str] = frozenset({"controls", "all"})
RETRIEVAL_POLICIES: frozenset[str] = frozenset(
    {"all", "within_batch", "cross_batch", "cross_plate"}
)
RETRIEVAL_METRICS: frozenset[str] = frozenset({"cosine", "pearson", "euclidean"})
AGGREGATIONS: frozenset[str] = frozenset({"mean", "median"})
CORRELATION_SCOPES: frozenset[str] = frozenset({"all", "control"})
FEATURE_GROUPINGS: frozenset[str] = frozenset({"stain", "channel", "object", "family", "group"})
SIMILARITY_METRICS: frozenset[str] = frozenset({"pearson", "cosine", "euclidean"})
EMBEDDINGS: frozenset[str] = frozenset({"pca", "tsne", "umap"})


def _build[T](cls: type[T], data: Any, section: str) -> T:
    """Instantiate a config dataclass, rejecting unknown or malformed keys.

    Nested sections are declared in :data:`_NESTED` rather than inferred from
    annotations, which are plain strings under ``from __future__ import annotations``.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Section {section!r} must be a mapping, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown keys in {section}: {sorted(unknown)}. Allowed: {sorted(known)}")
    values = dict(data)
    for name, nested_cls in _NESTED.get(cls, {}).items():
        if values.get(name) is not None:
            values[name] = _build(nested_cls, values[name], f"{section}.{name}")
    return cls(**values)


@dataclass(frozen=True)
class SchemaConfig:
    """How to read the input table and which columns mean what."""

    level: str = "well"
    mapping: dict[str, str] = field(default_factory=dict)
    sample_id_from: list[str] = field(default_factory=list)
    drop_prefixes: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURE_PREFIXES))
    features: list[str] | None = None
    metadata: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=lambda: ["moa"])
    plate_map: str | None = None
    join_keys: list[str] = field(default_factory=list)
    # why: the organizers' bonus file holds 85 wells, of which 20 are the data set.
    drop_unmapped: bool = False

    def __post_init__(self) -> None:
        if self.plate_map and not self.join_keys:
            raise ConfigError("schema.plate_map requires schema.join_keys")


@dataclass(frozen=True)
class SelectionConfig:
    """Thresholds for dropping unusable or redundant features."""

    max_missing: float = 0.4
    correlation: float = 0.95
    min_variance: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_missing <= 1.0:
            raise ConfigError("selection.max_missing must be between 0 and 1")
        if not 0.0 <= self.correlation <= 1.0:
            raise ConfigError("selection.correlation must be between 0 and 1")


@dataclass(frozen=True)
class NormalizationConfig:
    """Which reference the profiles are centred and scaled against."""

    strategy: str = "standard"
    scope: str = "controls"
    negative_control: str = "negative"
    treatment_label: str = "treatment"
    min_controls: int = 3
    ddof: int = 0

    def __post_init__(self) -> None:
        if self.ddof not in (0, 1):
            raise ConfigError("normalization.ddof must be 0 or 1")
        if self.strategy not in NORMALIZATION_STRATEGIES:
            raise ConfigError(
                f"normalization.strategy must be one of {sorted(NORMALIZATION_STRATEGIES)}"
            )
        if self.scope not in NORMALIZATION_SCOPES:
            raise ConfigError(f"normalization.scope must be one of {sorted(NORMALIZATION_SCOPES)}")
        if self.min_controls < 1:
            raise ConfigError("normalization.min_controls must be at least 1")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Aggregation, feature selection and normalization settings."""

    aggregation: str = "median"
    backend: str = "local"
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    transform_file: str | None = None
    consensus: str | None = None

    def __post_init__(self) -> None:
        if self.aggregation not in AGGREGATIONS:
            raise ConfigError(f"preprocessing.aggregation must be one of {sorted(AGGREGATIONS)}")
        if self.consensus is not None and self.consensus not in AGGREGATIONS:
            raise ConfigError(f"preprocessing.consensus must be one of {sorted(AGGREGATIONS)}")


@dataclass(frozen=True)
class RetrievalConfig:
    """How replicate retrieval ranks candidates and which policies to report."""

    metric: str = "cosine"
    k: int = 5
    relevance: str = "condition_id"
    policies: list[str] = field(default_factory=lambda: ["all", "within_batch", "cross_batch"])
    exclude_same_compound: bool = False

    def __post_init__(self) -> None:
        if self.metric not in RETRIEVAL_METRICS:
            raise ConfigError(f"retrieval.metric must be one of {sorted(RETRIEVAL_METRICS)}")
        if self.k < 1:
            raise ConfigError("retrieval.k must be at least 1")
        unknown = set(self.policies) - RETRIEVAL_POLICIES
        if unknown:
            raise ConfigError(f"Unknown retrieval policies: {sorted(unknown)}")


@dataclass(frozen=True)
class ClassificationConfig:
    """Supervised baseline: target, grouping and the candidate models."""

    target: str = "moa"
    group: str = "compound_id"
    models: list[str] = field(default_factory=lambda: ["dummy", "logistic", "knn", "forest"])
    model_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    selection_metric: str = "macro_f1"
    metrics: list[str] = field(default_factory=lambda: ["macro_f1", "balanced_accuracy"])
    split_file: str | None = None
    test_folds: int = 5
    validation_folds: int = 4

    def __post_init__(self) -> None:
        if min(self.test_folds, self.validation_folds) < 2:
            raise ConfigError("classification fold counts must be at least 2")
        if not self.models:
            raise ConfigError("classification.models must list at least one model")


@dataclass(frozen=True)
class WarmupConfig:
    """The official warm-up recipe, with every undecided detail named.

    Defaults reproduce the organizers' wording. Anything their slides left
    open — the degrees of freedom of the standard deviation, which rows the
    correlation is measured on — is a field here rather than a constant in the
    code, so an answer from Enamine changes one line of YAML.
    """

    count_feature: str | None = None
    condition: str = "condition_id"
    control_condition: str = "DMSO"
    cv_threshold: float = 0.001
    correlation: float = 0.95
    correlation_scope: str = "all"
    ddof: int = 0
    reproducibility_threshold: float = 0.8
    group_by: str = "stain"

    def __post_init__(self) -> None:
        if not 0.0 <= self.cv_threshold < 1.0:
            raise ConfigError("warmup.cv_threshold is a fraction: 0.1% is 0.001")
        if not 0.0 < self.correlation <= 1.0:
            raise ConfigError("warmup.correlation must be between 0 and 1")
        if self.correlation_scope not in CORRELATION_SCOPES:
            raise ConfigError(
                f"warmup.correlation_scope must be one of {sorted(CORRELATION_SCOPES)}"
            )
        if self.ddof not in (0, 1):
            raise ConfigError("warmup.ddof must be 0 or 1")
        if self.group_by not in FEATURE_GROUPINGS:
            raise ConfigError(f"warmup.group_by must be one of {sorted(FEATURE_GROUPINGS)}")


@dataclass(frozen=True)
class AnalysisConfig:
    """The main analysis: comparison, dose response and the density check."""

    similarity_metrics: list[str] = field(default_factory=lambda: ["pearson", "cosine"])
    neighbours: int = 2
    top_features: int = 10
    density_threshold: float = 0.8
    density_method: str = "spearman"
    null_draws: int = 2000
    alpha: float = 0.05
    embeddings: list[str] = field(default_factory=lambda: ["pca", "tsne", "umap"])
    embedding_neighbours: int = 8
    #: Weakest doses of each compound left out when the shared axis is estimated:
    #: a profile that does not clear the noise has no direction worth averaging.
    shared_axis_skip_doses: int = 1

    def __post_init__(self) -> None:
        if self.shared_axis_skip_doses < 0:
            raise ConfigError("analysis.shared_axis_skip_doses must not be negative")
        unknown_embeddings = set(self.embeddings) - EMBEDDINGS
        if unknown_embeddings:
            raise ConfigError(f"Unknown embeddings: {sorted(unknown_embeddings)}")
        if self.embedding_neighbours < 2:
            raise ConfigError("analysis.embedding_neighbours must be at least 2")
        if self.null_draws < 1:
            raise ConfigError("analysis.null_draws must be at least 1")
        if not 0.0 < self.alpha < 1.0:
            raise ConfigError("analysis.alpha must be between 0 and 1")
        unknown = set(self.similarity_metrics) - SIMILARITY_METRICS
        if unknown:
            raise ConfigError(f"Unknown similarity metrics: {sorted(unknown)}")
        if min(self.neighbours, self.top_features) < 1:
            raise ConfigError("analysis.neighbours and .top_features must be at least 1")
        if not 0.0 < self.density_threshold <= 1.0:
            raise ConfigError("analysis.density_threshold must be between 0 and 1")
        if self.density_method not in {"spearman", "pearson"}:
            raise ConfigError("analysis.density_method must be spearman or pearson")


@dataclass(frozen=True)
class BonusConfig:
    """Where the mechanism-of-action expectations live."""

    classes: str = "configs/moa_classes.yaml"
    compound: str | None = None
    reference: str = "configs/lincs_reference.yaml"
    #: ``moa-reference-directions.csv`` of a finished ``moa_reference`` run; when
    #: set, the derived quantities of compound X are put next to it.
    reference_directions: str | None = None

    def __post_init__(self) -> None:
        if not self.classes:
            raise ConfigError("bonus.classes must point at a YAML file of MoA classes")


@dataclass(frozen=True)
class ManifestConfig:
    """Provenance of an acquired public dataset."""

    url: str
    terms: str
    subset: str
    retrieved: str | None = None


@dataclass(frozen=True)
class Config:
    """A complete workflow description, as loaded from one YAML file."""

    task: str
    input: str | list[str]
    output: str = "runs"
    source: str = "external"
    seed: int = 42
    schema: SchemaConfig = field(default_factory=SchemaConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    bonus: BonusConfig = field(default_factory=BonusConfig)
    manifest: ManifestConfig | None = None
    generator: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.input, str):
            if not self.input:
                raise ConfigError("input must be a non-empty path")
        elif not (isinstance(self.input, list) and self.input and all(map(_is_path, self.input))):
            raise ConfigError("input must be a path, a glob pattern or a list of paths")

    @property
    def input_paths(self) -> list[Path]:
        """Every input table, with glob patterns expanded and sorted.

        One plate per file is the normal shape of a Cell Painting release, so a
        config may name a directory glob (``data/external/*.parquet``) or an
        explicit list instead of a single file.

        Raises:
            ConfigError: a pattern matches nothing, or a named file is absent.
        """
        patterns = [self.input] if isinstance(self.input, str) else list(self.input)
        paths: list[Path] = []
        for pattern in patterns:
            matched = sorted(Path().glob(pattern)) if _is_glob(pattern) else [Path(pattern)]
            if not matched:
                raise ConfigError(f"Input pattern {pattern!r} matches no file")
            paths.extend(matched)
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise ConfigError(f"Input files are missing: {[str(path) for path in missing]}")
        return paths

    @property
    def input_path(self) -> Path:
        """The first input table; also the destination used by ``generate``."""
        return Path(self.input if isinstance(self.input, str) else self.input[0])

    @property
    def output_path(self) -> Path:
        """The directory that collects run directories."""
        return Path(self.output)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Build a config from already-parsed YAML."""
        return _build(cls, data, "workflow")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Read and validate a YAML configuration file."""
        text = Path(path).read_text()
        parsed = yaml.safe_load(text)
        if not isinstance(parsed, dict):
            raise ConfigError(f"{path} does not contain a YAML mapping")
        return cls.from_dict(parsed)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable snapshot, stored next to every run."""
        return _as_dict(self)


_NESTED: dict[type, dict[str, type]] = {
    Config: {
        "schema": SchemaConfig,
        "preprocessing": PreprocessingConfig,
        "retrieval": RetrievalConfig,
        "classification": ClassificationConfig,
        "warmup": WarmupConfig,
        "analysis": AnalysisConfig,
        "bonus": BonusConfig,
        "manifest": ManifestConfig,
    },
    PreprocessingConfig: {
        "selection": SelectionConfig,
        "normalization": NormalizationConfig,
    },
}


def _is_path(value: Any) -> bool:
    """Whether a config entry looks like a usable path."""
    return isinstance(value, str) and bool(value)


def _is_glob(pattern: str) -> bool:
    """Whether a path string is a glob pattern rather than a literal file."""
    return any(character in pattern for character in "*?[")


def _as_dict(value: Any) -> Any:
    """Recursively convert dataclasses to plain dictionaries."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _as_dict(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _as_dict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_as_dict(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value
