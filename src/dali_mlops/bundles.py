"""Knowledge bundles: ``units.joblib`` plus ``manifest.json`` under ``<bundle uuid>/`` in the Data Lake."""

import io
import json
import logging
from uuid import UUID

from .publication import load_object
from .types import BundleFiles, BundleUnits, Checkpoint, ExtractOutput, KnowledgeUnit, SDKError

FORMAT_VERSION = 1
UNITS_FILE = "units.joblib"
MANIFEST_FILE = "manifest.json"
MAX_BUNDLE_BYTES = 200 * 1024**2
WARN_BUNDLE_BYTES = 100 * 1024**2
logger = logging.getLogger(__name__)


def bundle_uuid(value, name="bundle id"):
    try:
        return str(UUID(value))
    except (ValueError, AttributeError, TypeError):
        raise ValueError(f"Each {name} must be a UUID.") from None


def normalize_extract(result):
    """``(units, feature_names, feature_schema_hash)`` from what the author's ``extract`` returned."""
    if isinstance(result, ExtractOutput):
        units, names, digest = list(result.units), list(result.feature_names), result.feature_schema_hash
    elif isinstance(result, (list, tuple)):
        units, names, digest = list(result), [], None
    else:
        raise TypeError("extract must return a list of KnowledgeUnit or an ExtractOutput.")
    if not units or not all(isinstance(unit, KnowledgeUnit) for unit in units):
        raise TypeError("extract must return a nonempty list of KnowledgeUnit.")
    if not all(isinstance(name, str) for name in names) or (digest is not None and not isinstance(digest, str)):
        raise TypeError("feature_names must be strings and feature_schema_hash a string.")
    return units, names, digest


def dump_units(units):
    import joblib

    buffer = io.BytesIO()
    joblib.dump([unit.data for unit in units], buffer)
    return buffer.getvalue()


def build_bundle(bundle_id, source_model_uri, model_type, result):
    """Serialize what ``extract`` returned. Returns the files to publish and the units for an in-run join."""
    bundle_id = bundle_uuid(bundle_id)
    units, names, digest = normalize_extract(result)
    manifest = {
        "format_version": FORMAT_VERSION, "model_type": model_type, "bundle_id": bundle_id,
        "source_model_uri": source_model_uri, "feature_schema_hash": digest, "feature_names": names,
        "units": [{"index": index, "kind": unit.kind, **unit.meta} for index, unit in enumerate(units)],
    }
    try:
        manifest_bytes = json.dumps(manifest, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError):
        raise ValueError("KnowledgeUnit.meta must be plain JSON with finite numbers.") from None
    try:
        blob = dump_units(units)
    except ImportError:
        raise ImportError("Bundling units needs joblib. Install scikit-learn or joblib in the pipeline requirements.") from None
    except Exception as error:
        raise SDKError(f"The units could not be serialized with joblib ({type(error).__name__}).") from None
    if len(blob) > MAX_BUNDLE_BYTES:
        raise SDKError(f"The units take {len(blob) >> 20} MiB, above the limit of {MAX_BUNDLE_BYTES >> 20} MiB per bundle.")
    if len(blob) > WARN_BUNDLE_BYTES:
        logger.warning("The bundle of %s is %d MiB. Large bundles slow down joins.", source_model_uri, len(blob) >> 20)
    files = BundleFiles(
        bundle_id, source_model_uri, len(units),
        Checkpoint.from_bytes(blob, UNITS_FILE), Checkpoint.from_bytes(manifest_bytes, MANIFEST_FILE, "application/json"),
    )
    return files, BundleUnits(bundle_id, source_model_uri, manifest, units)


def read_bundle(manifest, blob, model_type):
    """Rebuild a ``BundleUnits`` from the bytes of ``manifest.json`` and ``units.joblib``."""
    import joblib

    try:
        manifest = json.loads(manifest)
        entries = manifest["units"]
        if manifest["format_version"] != FORMAT_VERSION or not isinstance(entries, list):
            raise ValueError
        bundle_id, source = bundle_uuid(manifest["bundle_id"]), manifest["source_model_uri"]
    except (ValueError, KeyError, TypeError):
        raise SDKError(f"The bundle manifest is not a format {FORMAT_VERSION} manifest.") from None
    if manifest.get("model_type") != model_type:
        raise SDKError(f"The bundle holds knowledge of model type '{manifest.get('model_type')}', not '{model_type}'.")
    try:
        data = joblib.load(io.BytesIO(blob))
    except Exception as error:
        raise SDKError(f"The bundle units could not be loaded with the packages of this run ({type(error).__name__}).") from None
    if not isinstance(data, list) or len(data) != len(entries) or not entries:
        raise SDKError("The bundle units do not match the manifest.")
    units = []
    for index, (entry, item) in enumerate(zip(entries, data)):
        if not isinstance(entry, dict) or entry.get("index") != index or not isinstance(entry.get("kind"), str):
            raise SDKError("The bundle manifest lists its units out of order.")
        units.append(KnowledgeUnit(entry["kind"], item, {k: v for k, v in entry.items() if k not in ("index", "kind")}))
    return BundleUnits(bundle_id, source, manifest, units)


def load_bundle(manifest_uri, model_type, client=None, bucket=None):
    """Download a stored bundle from its manifest URI, verifying the sha256 of both objects."""
    kwargs = {"what": "bundle", "file_hint": MANIFEST_FILE, "client": client, "bucket": bucket}
    manifest = load_object(manifest_uri, label="bundle manifest", media_type="application/json", limit=MAX_BUNDLE_BYTES, **kwargs)
    if manifest.filename != MANIFEST_FILE:
        raise SDKError(f"The bundle URI must end with {MANIFEST_FILE}.")
    units_uri = manifest_uri[: -len(MANIFEST_FILE)] + UNITS_FILE
    kwargs["file_hint"] = UNITS_FILE
    units = load_object(units_uri, label="bundle units", limit=MAX_BUNDLE_BYTES, **kwargs)
    bundle = read_bundle(manifest.data, units.data, model_type)
    if not manifest_uri.endswith(f"/{bundle.bundle_id}/{MANIFEST_FILE}"):
        raise SDKError("The bundle manifest belongs to another bundle id.")
    return bundle
