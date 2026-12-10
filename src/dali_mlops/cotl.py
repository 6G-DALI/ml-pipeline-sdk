"""Cooperative transfer learning pipelines: ``dali_cotl``, the author writes only ``extract`` and ``join``.

    cotl = dali_cotl(name="cotl_rf", model_type="rf_regressor", dataset="csv", requirements=[...])

    @cotl.extract
    def extract(model: Checkpoint) -> list[KnowledgeUnit]: ...

    @cotl.join
    def join(target: Checkpoint, units: list[BundleUnits], df: pd.DataFrame, N_replace: int = 2) -> JoinOutput | NotImproved: ...

``@cotl.join`` returns the ZenML pipeline (bind it to the name you want the platform to show as the function).
The decorator adds the reserved parameters of run contract v5, loads and verifies every checkpoint and bundle
from the Data Lake, calls your functions and publishes bundles, checkpoint, model and result in that order.
"""

import functools
import inspect
import json
import logging
import typing

from zenml import log_metadata, step
from zenml import pipeline as zenml_pipeline
from zenml.utils import source_utils

from .bundles import build_bundle, bundle_uuid, load_bundle
from .config import datalake_bucket
from .materializers import CotlOutcomeMaterializer
from .metrics import normalize_metrics
from .pipeline import KEYWORD, RETRIEVAL, docker_settings
from . import publication
from .publication import BUCKET, LARGE_CHECKPOINT_BYTES, load_base, model_version, stem, upload_model
from .spec import COTL_RESERVED_NAMES, COTL_STAGES, DATASET_FORMATS, RESERVED_COTL
from .types import Checkpoint, CotlOutcome, ExportedModel, JoinOutput, NotImproved, Replacement, SDKError, safe_filename

logger = logging.getLogger(__name__)
COTL_ANNOTATIONS = {
    "stage": str, "target_model_uri": str | None, "source_model_uris": list[str], "bundle_ids": list[str],
    "bundle_uris": list[str], "dataset_id": str | None, "asset_id": str | None, "dataspace_model_id": str | None,
    "run_name": str, "experiment_name": str,
}
POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def check_author_function(function, leading, role):
    """``function`` takes ``leading`` positional parameters, then only plain parameters of its own."""
    parameters = list(inspect.signature(function).parameters.values())
    if len(parameters) < leading or any(p.kind not in POSITIONAL for p in parameters[:leading]):
        raise TypeError(f"{function.__name__} ({role}) must take {leading} positional parameter(s) first.")
    for parameter in parameters[leading:]:
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"{function.__name__} cannot use *args or **kwargs.")
    clash = sorted(COTL_RESERVED_NAMES.intersection(p.name for p in parameters[leading:]))
    if clash:
        raise TypeError(f"{function.__name__} declares reserved parameters {clash}. The platform sets them.")
    return parameters[leading:]


def cotl_signature(function, has_dataset):
    """The pipeline signature: the reserved parameters of run contract v5, then the author's own."""
    hints = typing.get_type_hints(function)
    own = check_author_function(function, 2 + has_dataset, "join")
    own = [p.replace(kind=KEYWORD, annotation=hints.get(p.name, p.annotation)) for p in own]
    reserved = [
        inspect.Parameter(
            item["name"], KEYWORD, annotation=COTL_ANNOTATIONS[item["name"]],
            default=inspect.Parameter.empty if item["required"] else item["default"],
        )
        for item in RESERVED_COTL if has_dataset or not item["dataset"]
    ]
    merged = reserved + own
    ordered = [p for p in merged if p.default is p.empty] + [p for p in merged if p.default is not p.empty]
    return inspect.Signature(ordered, return_annotation=dict)


def plan(stage, target_model_uri, source_model_uris, bundle_ids, bundle_uris, dataset_id, dataspace_model_id, has_dataset):
    """Check what the stage needs before anything is read or written. Returns the four lists to work on."""
    if stage not in COTL_STAGES:
        raise ValueError(f"stage must be one of {', '.join(COTL_STAGES)}.")
    sources, ids, reuse = list(source_model_uris or []), list(bundle_ids or []), list(bundle_uris or [])
    if stage != "extract" and not target_model_uri:
        raise ValueError(f"Stage '{stage}' needs target_model_uri.")
    if stage != "join":
        if not sources:
            raise ValueError(f"Stage '{stage}' needs source_model_uris." if stage == "extract" else
                             "Stage 'full' needs source_model_uris (use stage 'join' to reuse stored bundles).")
        if len(ids) != len(sources):
            raise ValueError("Provide one bundle id per source model, in the same order.")
        ids = [bundle_uuid(value) for value in ids]
        if len(set(ids)) != len(ids):
            raise ValueError("The bundle ids must be different.")
    else:
        sources, ids = [], []
    if stage == "extract":
        reuse = []
    elif stage == "join" and not reuse:
        raise ValueError("Stage 'join' needs bundle_uris.")
    if len(set(reuse)) != len(reuse):
        raise ValueError("The bundle URIs must be different.")
    if stage != "extract":
        model_version(dataspace_model_id)
        if has_dataset and not dataset_id:
            raise ValueError(f"Stage '{stage}' needs dataset_id.")
    return sources, ids, reuse


@step(enable_cache=False, output_materializers=CotlOutcomeMaterializer)
def cotl_run(
    logic: str,
    stage: str,
    target_model_uri: str | None,
    source_model_uris: list[str],
    bundle_ids: list[str],
    bundle_uris: list[str],
    dataset_id: str | None,
    asset_id: str | None,
    dataspace_model_id: str | None,
    hyperparameters: dict,
) -> CotlOutcome:
    """Load the checkpoints and bundles, run the author's ``extract`` and ``join`` and return bytes only."""
    declaration = source_utils.load(logic).cotl
    sources, ids, reuse = plan(
        stage, target_model_uri, source_model_uris, bundle_ids, bundle_uris, dataset_id, dataspace_model_id,
        declaration.dataset is not None,
    )
    if stage == "extract" or stage == "full":
        if declaration.extract_function is None:
            raise SDKError("This CoTL pipeline defines no extract function.")
    client = publication.datalake_client()
    bucket = datalake_bucket()
    files, units = [], []
    for uri, bundle_id in zip(sources, ids):
        checkpoint = load_base(uri, client, bucket)
        bundle, loaded = build_bundle(bundle_id, uri, declaration.model_type, declaration.extract_function(checkpoint))
        files.append(bundle)
        units.append(loaded)
    for uri in reuse:
        units.append(load_bundle(uri, declaration.model_type, client, bucket))
    known = {bundle.bundle_id: len(bundle.units) for bundle in units}
    if len(known) != len(units):
        raise SDKError("The same bundle was given twice.")
    joined = None
    if stage != "extract":
        target = load_base(target_model_uri, client, bucket)
        leading = [target, units]
        if declaration.dataset is not None:
            leading.append(RETRIEVAL[declaration.dataset].entrypoint(dataset_id, asset_id))
        joined = declaration.join_function(*leading, **hyperparameters)
        if not isinstance(joined, (JoinOutput, NotImproved)):
            raise TypeError("join must return JoinOutput(...) or NotImproved(...).")
    return CotlOutcome(stage, files, joined, known)


def file_entry(uploaded):
    return {key: value for key, value in uploaded.items() if key != "dataspace_model_id"}


def selection_of(output, known):
    """``selection`` and ``provenance`` of 4.2, derived from the replacements the author reports."""
    if not isinstance(output.unit_count, int) or output.unit_count < 1:
        raise ValueError("JoinOutput.unit_count must be a positive integer.")
    replaced = {}
    for item in output.replaced:
        if not isinstance(item, Replacement):
            raise TypeError("JoinOutput.replaced must hold Replacement objects.")
        if not 0 <= item.index < output.unit_count or item.index in replaced:
            raise ValueError(f"Replacement index {item.index} is out of range or repeated.")
        if item.bundle_id not in known or not 0 <= item.unit_index < known[item.bundle_id]:
            raise ValueError(f"Replacement {item.index} refers to a unit that is not in the bundles of this run.")
        replaced[item.index] = item
    entries = [
        {"index": item.index, "from_bundle_id": item.bundle_id, "unit_index": item.unit_index,
         "target_rmse": item.target_rmse, "donor_rmse": item.donor_rmse}
        for item in sorted(replaced.values(), key=lambda item: item.index)
    ]
    provenance = [
        {"index": index, "origin": "bundle", "bundle_id": replaced[index].bundle_id, "unit_index": replaced[index].unit_index}
        if index in replaced else {"index": index, "origin": "target"}
        for index in range(output.unit_count)
    ]
    return {"replaced": entries, "retained": output.unit_count - len(entries)}, provenance


def publish_cotl(client, outcome, dataspace_model_id, run_name, experiment_name="", bucket=None):
    """Validate everything, then publish bundles, checkpoint and model in that order. Returns the ``api_result``."""
    bucket = bucket or BUCKET
    joined = outcome.join
    result = {"run_name": run_name, "experiment_name": experiment_name or None, "status": "SUCCESS", "stage": outcome.stage}
    version = None
    if outcome.stage == "extract":
        result["outcome"] = "extracted"
    elif isinstance(joined, NotImproved):
        result["outcome"] = "not_improved"
        result["baseline_metrics"] = normalize_metrics(joined.baseline_metrics)
        result["metrics"] = normalize_metrics(joined.candidate_metrics)
    else:
        result["outcome"] = "registered"
        version = model_version(dataspace_model_id)
        if not isinstance(joined.model, ExportedModel) or not isinstance(joined.checkpoint, Checkpoint):
            raise TypeError("JoinOutput needs an ExportedModel and a Checkpoint.")
        if stem(joined.checkpoint.filename) == stem(joined.model.filename):
            raise ValueError(
                "The checkpoint and the model need different file names without the extension "
                f"('{joined.checkpoint.filename}' and '{joined.model.filename}'): the platform derives asset ids from the stem."
            )
        result["baseline_metrics"] = normalize_metrics(joined.baseline_metrics)
        result["metrics"] = normalize_metrics(joined.metrics)
        selection, provenance = selection_of(joined, outcome.known_bundles)
        if len(joined.checkpoint.data) > LARGE_CHECKPOINT_BYTES:
            logger.warning("The checkpoint is %d MiB. Large checkpoints slow down later runs.", len(joined.checkpoint.data) >> 20)
    published = [
        {"bundle_id": files.bundle_id, "source_model_uri": files.source_model_uri, "unit_count": files.unit_count,
         "units": file_entry(upload_model(client, files.units, files.bundle_id, bucket, "bundle units")),
         "manifest": file_entry(upload_model(client, files.manifest, files.bundle_id, bucket, "bundle manifest"))}
        for files in outcome.bundles
    ]
    if published:
        result["bundles"] = published
    if version is not None:
        result["checkpoint"] = upload_model(client, joined.checkpoint, version, bucket, "checkpoint")
        result["model"] = upload_model(client, joined.model, version, bucket)
        result["selection"], result["provenance"] = selection, provenance
    return result


@step(enable_cache=False)
def save_cotl_result(
    outcome: CotlOutcome, dataspace_model_id: str | None, run_name: str, experiment_name: str = "",
) -> dict:
    """Publish a CoTL run to the Data Lake and report the MO result."""
    result = publish_cotl(publication.datalake_client(), outcome, dataspace_model_id, run_name, experiment_name, datalake_bucket())
    log_metadata(metadata={"api_result": result, **({"metrics": result["metrics"]} if "metrics" in result else {})})
    logger.info("api_result=%s", json.dumps(result, allow_nan=False))
    return result


class Cotl:
    """The declaration returned by ``dali_cotl``: collects ``extract`` and ``join`` and builds the pipeline."""

    def __init__(self, *, name, model_type, dataset, base_image, requirements, environment, enable_cache, options):
        self.name, self.model_type, self.dataset = name, model_type, dataset
        self.base_image, self.requirements, self.environment = base_image, requirements, environment
        self.enable_cache, self.options = enable_cache, options
        self.extract_function = None
        self.join_function = None
        self.pipeline = None

    def extract(self, function):
        """Register ``extract(model: Checkpoint) -> list[KnowledgeUnit]``. Returns the function unchanged."""
        if self.extract_function is not None:
            raise TypeError("This CoTL pipeline already has an extract function.")
        check_author_function(function, 1, "extract")
        if len(inspect.signature(function).parameters) != 1:
            raise TypeError(f"{function.__name__} (extract) takes only the checkpoint of the model to extract from.")
        self.extract_function = function
        return function

    def join(self, function):
        """Register ``join`` and return the ZenML pipeline. See the module docstring for the signature."""
        if self.join_function is not None:
            raise TypeError("This CoTL pipeline already has a join function.")
        signature = cotl_signature(function, self.dataset is not None)
        self.join_function = function
        has_dataset = self.dataset is not None

        @functools.wraps(function)
        def pipeline_body(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = dict(bound.arguments)
            reserved = {name: values.pop(name) for name in COTL_RESERVED_NAMES if name in values}
            reserved.setdefault("dataset_id", None)
            reserved.setdefault("asset_id", None)
            logic = source_utils.resolve(function, skip_validation=True).import_path
            outcome = cotl_run(
                logic, reserved["stage"], reserved["target_model_uri"], list(reserved["source_model_uris"]),
                list(reserved["bundle_ids"]), list(reserved["bundle_uris"]), reserved["dataset_id"], reserved["asset_id"],
                reserved["dataspace_model_id"], values,
            )
            return save_cotl_result(outcome, reserved["dataspace_model_id"], reserved["run_name"], reserved["experiment_name"])

        pipeline_body.__signature__ = signature
        pipeline_body.__annotations__ = {
            **{name: parameter.annotation for name, parameter in signature.parameters.items()}, "return": dict,
        }
        settings = dict(self.options.get("settings") or {})
        docker = docker_settings(self.base_image, self.requirements)
        if docker is not None:
            settings.setdefault("docker", docker)
        extra = {key: value for key, value in self.options.items() if key != "settings"}
        if settings:
            extra["settings"] = settings
        if self.environment:
            extra["environment"] = dict(self.environment)
        self.pipeline = zenml_pipeline(name=self.name or function.__name__, enable_cache=self.enable_cache, **extra)(pipeline_body)
        self.pipeline.cotl = self
        return self.pipeline


def dali_cotl(
    *, model_type, name=None, dataset="csv", base_image=None, requirements=None, environment=None,
    enable_cache=False, **options,
):
    """Declare a cooperative transfer learning pipeline for one model type.

    ``model_type`` names the kind of model whose knowledge the pipeline handles (``"rf_regressor"``): the
    platform matches the pipeline to model versions by it. ``dataset`` is the format of the validation dataset
    (as for ``dali_pipeline``) or None. Returns a declaration whose ``extract`` and ``join`` decorators take the
    two functions with the ML logic.
    """
    if not isinstance(model_type, str):
        raise TypeError("model_type must be a string.")
    safe_filename(model_type)
    if dataset is not None and dataset not in DATASET_FORMATS:
        raise ValueError(f"dataset must be one of {', '.join(DATASET_FORMATS)} or None.")
    return Cotl(
        name=name, model_type=model_type, dataset=dataset, base_image=base_image, requirements=requirements,
        environment=environment, enable_cache=enable_cache, options=options,
    )
