"""Portable SDK artifact types."""

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import Any, BinaryIO


class SDKError(RuntimeError):
    """A sanitized operational failure."""


def safe_filename(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", name):
        raise ValueError("Use a safe filename containing letters, digits, dots, underscores or hyphens.")
    return name


@dataclass(frozen=True)
class DatasetFile:
    filename: str
    media_type: str | None
    dataset_id: str
    asset_id: str
    storage_uri: str
    agreement_id: str
    transfer_id: str
    size_bytes: int

    def open(self, mode: str = "rb") -> BinaryIO:
        """Open the staged object using the current worker's stack connection."""
        if mode != "rb":
            raise ValueError("DatasetFile supports only rb mode.")
        from .storage import open_staged

        return open_staged(self.storage_uri, self.size_bytes)


@dataclass(frozen=True)
class ExportedModel:
    filename: str
    media_type: str
    data: bytes

    def __post_init__(self) -> None:
        safe_filename(self.filename)
        if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", self.media_type):
            raise ValueError("Provide a MIME media type such as application/onnx.")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("Provide a nonempty exported model as bytes.")

    @classmethod
    def from_file(cls, path: str | Path, media_type: str = "application/onnx") -> "ExportedModel":
        path = Path(path)
        return cls(path.name, media_type, path.read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes, filename: str = "model.onnx", media_type: str = "application/onnx") -> "ExportedModel":
        return cls(filename, media_type, data)

    def open(self) -> BytesIO:
        return BytesIO(self.data)


@dataclass(frozen=True)
class Checkpoint:
    """Training state a later run can resume from: bytes in a format the author chooses."""

    filename: str
    media_type: str = "application/octet-stream"
    data: bytes = b""

    def __post_init__(self) -> None:
        safe_filename(self.filename)
        if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", self.media_type):
            raise ValueError("Provide a MIME media type such as application/octet-stream.")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("Provide a nonempty checkpoint as bytes.")

    @classmethod
    def from_file(cls, path: str | Path, media_type: str = "application/octet-stream") -> "Checkpoint":
        path = Path(path)
        return cls(path.name, media_type, path.read_bytes())

    @classmethod
    def from_bytes(
        cls, data: bytes, filename: str = "checkpoint.bin", media_type: str = "application/octet-stream",
    ) -> "Checkpoint":
        return cls(filename, media_type, data)

    def open(self) -> BytesIO:
        return BytesIO(self.data)


@dataclass(frozen=True)
class TrainingOutput:
    """What a pipeline body returns: the exported model, final metrics and optional per-epoch metrics.

    ``stats`` (optional) is the training statistics dict of ``dali_mlops.stats.training_stats``, which the
    platform stores to rank this version as a donor or target of cooperative transfer learning.
    """

    model: Any
    metrics: Any
    metric_history: Any = None
    checkpoint: Any = None
    stats: Any = None


@dataclass(frozen=True)
class KnowledgeUnit:
    """A piece of knowledge derived from a base model (for a random forest, one tree).

    ``kind`` names the sort of unit (``"tree"``), ``data`` is the unit itself (any joblib-picklable object)
    and ``meta`` is a flat JSON dict describing it (it goes into the bundle manifest).
    """

    kind: str
    data: Any
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        safe_filename(self.kind)
        if not isinstance(self.meta, dict) or not all(isinstance(key, str) for key in self.meta):
            raise ValueError("meta must be a dict with string keys.")
        if {"index", "kind"} & set(self.meta):
            raise ValueError("meta cannot use the keys 'index' and 'kind': the bundle manifest sets them.")


@dataclass(frozen=True)
class ExtractOutput:
    """What ``extract`` may return instead of a plain list of units: the units and what the manifest records.

    ``feature_names`` and ``feature_schema_hash`` (see ``dali_mlops.stats``) let a later join check that a
    bundle fits its target.
    """

    units: list
    feature_names: tuple = ()
    feature_schema_hash: str | None = None


@dataclass(frozen=True)
class BundleUnits:
    """A knowledge bundle as ``join`` receives it: its manifest and its units, in index order."""

    bundle_id: str
    source_model_uri: str
    manifest: dict
    units: list

    @property
    def feature_names(self) -> list:
        return list(self.manifest.get("feature_names") or [])

    @property
    def feature_schema_hash(self) -> str | None:
        return self.manifest.get("feature_schema_hash")

    def __len__(self) -> int:
        return len(self.units)


@dataclass(frozen=True)
class BundleFiles:
    """A bundle ready to publish: ``units.joblib`` and ``manifest.json`` under ``<bundle_id>/``."""

    bundle_id: str
    source_model_uri: str
    unit_count: int
    units: Checkpoint
    manifest: Checkpoint


@dataclass(frozen=True)
class Replacement:
    """One unit of the merged model that came from a bundle: its index in the merged model and its origin."""

    index: int
    bundle_id: str
    unit_index: int
    target_rmse: float | None = None
    donor_rmse: float | None = None


@dataclass(frozen=True)
class JoinOutput:
    """``join`` improved the target: the new model, its checkpoint, both sets of metrics and what changed.

    ``replaced`` lists the units taken from bundles and ``unit_count`` is the size of the merged model, so the
    platform can report the selection and the provenance of every unit.
    """

    model: ExportedModel
    checkpoint: Checkpoint
    metrics: dict
    baseline_metrics: dict
    replaced: list
    unit_count: int


@dataclass(frozen=True)
class NotImproved:
    """``join`` could not beat the target: no new version is created."""

    baseline_metrics: dict
    candidate_metrics: dict


@dataclass(frozen=True)
class CotlOutcome:
    """What a CoTL run hands from ``cotl_run`` to ``save_cotl_result``: bytes and small values only."""

    stage: str
    bundles: list
    join: Any
    known_bundles: dict
