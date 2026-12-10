# 6G-DALI Python MLOps SDK

A pipeline author writes only the ML logic. The SDK retrieves the dataset through the Data Space, publishes
the trained model to the Data Lake and reports metrics in the Data Space vocabulary. The ML Service Manager
(SM) chooses the dataset, the trained model version UUID and the run name, and the Meta-Orchestrator (MO)
runs the pipeline on the selected ZenML stack.

The distribution is `6g-dali-mlops` and imports as `dali_mlops`. Version 0.4 targets ZenML 0.94.6 (the
MO server version), Python 3.12.

## Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install .                    # the SDK
python -m pip install -e '.[example,test,release]'   # development
```

Extras: `parquet` (pyarrow), `torch` (`export_torch_onnx`), `example` (scikit-learn, skl2onnx, onnx).
The tests also need `onnxruntime` (in the `test` extra).

## Write a pipeline in 20 lines

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from zenml import step

from dali_mlops import ExportedModel, TrainingOutput, dali_pipeline
from dali_mlops.onnx import export_sklearn_onnx


@step
def fit(table: pd.DataFrame, target: str) -> ExportedModel:
    estimator = LinearRegression().fit(table.drop(columns=[target]).to_numpy(), table[target])
    return export_sklearn_onnx(estimator, input_name="features", feature_count=table.shape[1] - 1)


@dali_pipeline(dataset="csv", base_image="nmgrigor/zenml-kubeflow-runtime:v6")
def linear_pipeline(table: pd.DataFrame, target: str = "target"):
    return TrainingOutput(fit(table, target), {"mae": 0.0})
```

`@dali_pipeline` parameters:

| Parameter | Meaning |
| --- | --- |
| `name` | Pipeline name, default the function name |
| `dataset` | `"csv"` (default), `"tsv"`, `"parquet"`, `"json"`, `"jsonl"`, `"raw"` or `None` |
| `base_image` | Parent image the steps run in |
| `requirements` | List of requirements, or a path to a requirements file |
| `environment` | Overrides for the Data Space settings below, as a dict |
| `enable_cache` | Default `False` |
| `resumable` | Default `False`. `True` lets a run start from a previous version, see [Resume from a previous version](#resume-from-a-previous-version) |

What the decorator does:

- Adds the run contract parameters to the pipeline signature, so the MO's definitions list them. The function
  declares only its hyperparameters.
- Calls the retrieval step for the declared format and passes the loaded dataset as the **first argument**
  of your function (omitted with `dataset=None`).
- Calls `save_model` on what the function returns: `TrainingOutput(model, metrics, metric_history=None)`
  or a `(model, metrics)` tuple. `model` is an `ExportedModel`.
- Sets `DockerSettings(parent_image=base_image, requirements=requirements, skip_build=not requirements)`.
  With a base image and no requirements the image is used as is. With requirements ZenML builds an image,
  which needs an image builder and a container registry on the stack. With neither, no Docker settings are
  added.
- Keeps `__name__`, `__module__` and the source of your function, so ZenML resolves and snapshots the
  pipeline as the author's module attribute.

Your function cannot declare the reserved names or use `*args`/`**kwargs`.

### How the signature is built, and the fallback

The wrapper sets `__signature__` on the function it hands to `zenml.pipeline`. This was checked on ZenML
0.94.6: `inspect.signature(pipeline.entrypoint)`, the compiled parameters and local runs all see the reserved
parameters. A parser that **imports** the module therefore sees them. A parser that reads the source
**statically** (AST) sees only the function you wrote. `dali_mlops.spec` handles `@dali_pipeline` and adds
the reserved parameters itself, and the MO's own definitions are authoritative after registration.

If an MO cannot cope with a rewritten signature, use the explicit form: a plain `@pipeline` that declares the
reserved parameters itself and calls the steps by hand. This is what v0.1 required, and it still works:

```python
@pipeline(settings={"docker": DockerSettings(parent_image="img", skip_build=True)})
def explicit(dataset_id: str, dataspace_model_id: str, run_name: str, asset_id: str | None = None,
             experiment_name: str = "", n_estimators: int = 50) -> dict:
    table = retrieve_csv(dataset_id, asset_id)
    ...
    return save_model(model, metrics, dataspace_model_id, run_name, experiment_name)
```

## Run contract

The SM fills the reserved parameters. The author never does.

| Parameter | Filled with | Notes |
| --- | --- | --- |
| `dataset_id` | Piveau dataset id | Present when `dataset` is not `None` |
| `asset_id` | Chosen distribution, else omitted (`None`) | The SDK takes the only fetchable distribution. With several, the error lists them |
| `dataspace_model_id` | UUID of the future trained version | The model is written to `<uuid>/<filename>` with `If-None-Match: *` |
| `run_name` | SM process id | Also the MO run name |
| `experiment_name` | Training request name | Optional, default `""` |
| `base_model_uri` | `s3://` URI of the base version's checkpoint, else omitted (`None`) | Only for `resumable=True` pipelines (run contract v4) |
| hyperparameters | `training_config.hyperparameters` | Only the names the pipeline declares |

Signature order: required reserved parameters, required author parameters, then the defaulted ones.

## Results contract

The `save_model` step returns the `api_result`, writes it to the step metadata as `api_result` and logs it.
The MO serves it unchanged at `GET /runs/{run}/results`.

```json
{
  "run_name": "rf-demo-001",
  "experiment_name": "cpu-forecasting",
  "status": "SUCCESS",
  "metrics": {"model-mae": 2.3, "model-rmse": 3.1, "model-r2": 0.87},
  "metrics_history": [{"epoch": 0, "loss": 1.2}, {"epoch": 1, "loss": 0.8}],
  "model": {
    "dataspace_model_id": "96e968f1-f414-40d0-b4dd-8a37897edf74",
    "filename": "model.onnx",
    "datalake_uri": "s3://6g-dali-models/96e968f1-f414-40d0-b4dd-8a37897edf74/model.onnx",
    "datalake_size_bytes": 2560,
    "media_type": "application/onnx",
    "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  }
}
```

Resumable pipelines add two keys. `checkpoint` has the same keys as `model` (`datalake_uri` is
`s3://<bucket>/<dataspace_model_id>/<filename>`) and `base_model_uri` is the checkpoint the run started from,
`null` for a run from scratch.

```json
  "checkpoint": {"dataspace_model_id": "96e968f1-...", "filename": "checkpoint.joblib", "datalake_uri": "s3://6g-dali-models/96e968f1-.../checkpoint.joblib", "datalake_size_bytes": 123456, "media_type": "application/octet-stream", "sha256": "..."},
  "base_model_uri": "s3://6g-dali-models/<base uuid>/checkpoint.joblib"
```

`metrics_history` appears only when the pipeline returns a history: one dict per epoch, with an integer
`epoch`. `experiment_name` is `null` when empty. The consumer checks that `datalake_uri` is
`s3://<bucket>/<dataspace_model_id>/<filename>`.

### Metric names

Names are mapped to Data Space names, in the final metrics and in every history entry. Other names are
lower-cased and kebab-cased (`Train Loss` becomes `train-loss`). Two names that map to the same result are an
error. Values must be finite numbers.

| You write | Reported as |
| --- | --- |
| `accuracy` | `model-accuracy` |
| `f1`, `f1_score` | `model-f1` |
| `rmse` | `model-rmse` |
| `mae` | `model-mae` |
| `r2` | `model-r2` |
| `latency_ms`, `inference_latency_ms` | `inference-latency-ms` |
| `model_size_mb` | `model-size-mb` |

## Resume from a previous version

A *resumable* pipeline can start from the checkpoint of an earlier trained version of the same model entry
(fine-tuning, re-training on new data). The platform shows a "Start from" choice when it starts such a
pipeline and publishes the result as a new version derived from the base.

```python
@dali_pipeline(dataset="csv", resumable=True, requirements=["scikit-learn>=1.5,<1.10", "skl2onnx>=1.19,<2"])
def forest(df: pd.DataFrame, base: Checkpoint | None = None, extra_trees: int = 50):
    model, checkpoint = train(df, base, extra_trees)          # steps; `base` is None for a run from scratch
    return TrainingOutput(export(model), evaluate(model, df), checkpoint=checkpoint)
```

- The function takes `base: Checkpoint | None = None` right after the dataset (first, with `dataset=None`).
  `Checkpoint(filename, media_type, data)` holds bytes in a format you choose.
- The decorator adds the reserved parameter `base_model_uri` (`str | None`), downloads the object from the
  Data Lake with the `datalake-model-storage` secret, checks its size and the `sha256` metadata and passes the
  `Checkpoint` to your function. Any failure raises an `SDKError` with a clear sentence. The URI must be
  `s3://<bucket>/<version uuid>/<file>` in the configured Data Lake bucket.
- The function must return a checkpoint: `TrainingOutput(model, metrics, metric_history=None, checkpoint=...)`
  or the tuple `(model, metrics, metric_history, checkpoint)`. Without it a `TypeError` is raised.
- Helpers in `dali_mlops`: `dump_joblib(obj, filename="checkpoint.joblib")`, `load_joblib(checkpoint)`,
  `dump_torch_state(state_dict, filename="checkpoint.pt")` and
  `load_torch_state(checkpoint, map_location="cpu")` (tensors and plain containers only). Libraries are
  imported when a helper runs. A failed load says the checkpoint could not be loaded with the packages of this
  run: pin the same `requirements` in the pipeline that wrote it.
- Publication order is checkpoint, then the ONNX model, then the result. The checkpoint is written to
  `<uuid>/<filename>` next to the model, with the same conditional put and read-back verification. Its file
  name without extension must differ from the model's, because the platform derives asset ids from it.
  A checkpoint above 500 MiB logs a warning.
- Check the base against the new dataset in your own code (for example the feature count) and fail with a
  readable error. `examples/random_forest.py` grows the forest with `extra_trees` trees using `warm_start`.
  `examples/epoch_mlp.py` keeps a torch `state_dict` and continues the epoch numbering.
- Pipelines written for 0.2.0 do not change. They get no `base_model_uri`, no base download and the same
  result shape.

Security: loading a joblib or pickle checkpoint runs code, so only checkpoints the platform hands over are
loaded, after the SHA-256 check. The checkpoint is a Data Space distribution of the model record and is
downloadable by anyone with access to the record. Do not keep secrets in it.

## Training statistics

A training pipeline can publish the statistics the platform needs to rank its versions as donors or targets of
[cooperative transfer learning](#cooperative-transfer-learning). Return them in `TrainingOutput.stats`
(a dict; a step output works too). The SDK publishes them as `api_result["training_stats"]`. Without
`stats` the result keeps its old shape.

```python
from dali_mlops.stats import schema_hash_of, training_stats

features = pd.DataFrame(train_x, columns=FEATURE_NAMES)
stats = training_stats(
    features, schema_hash_of(features, "telemetry_next_cpu_v1"), target="next_cpu_percent",
    hyperparameters={"n_estimators": 50, "max_depth": 10},
    validation_split={"test_size": 0.2, "random_state": 42},
)
return TrainingOutput(export(model), metrics, checkpoint=checkpoint, stats=stats)
```

- `feature_schema_hash(feature_names, dtypes, definition)` is the SHA-256 of the feature definition: the name of
  the preprocessing (`definition`), then each feature name and dtype in order. ICOM's `past_cpu_v2` hash is the
  same computation. Two versions are comparable only when it is equal, so change the definition name whenever
  the preprocessing changes. `schema_hash_of(frame, definition)` reads names and dtypes from a DataFrame.
- `training_stats(frame, schema_hash, *, target, hyperparameters, validation_split, feature_names=None)` returns
  `feature_schema_hash`, `feature_names`, `target`, `hyperparameters`, `feature_mean`, `feature_std` (sample
  standard deviation, ddof=1, as pandas) and `validation_split`. Put the values the model was really built with
  in `hyperparameters`, as numbers: the ranking compares numeric hyperparameters. `validation_split` holds what a
  CoTL pipeline needs to rebuild your validation data (here `test_size`).
- `examples/random_forest.py` and `examples/resumable_rf.py` publish them.

## Cooperative transfer learning

Cooperative transfer learning (CoTL) improves a **target** model with knowledge from **donor** models of the
same kind. A *knowledge unit* is a piece of knowledge derived from a base model: for a random forest, one tree.
A CoTL pipeline has two stages. **Extract** turns a donor checkpoint into a *bundle* of units. **Join** takes the
target and the units, builds a better model if it can and publishes it as a new version. The author writes only
the two functions.

```python
cotl = dali_cotl(name="cotl_rf", model_type="rf_regressor", dataset="csv", requirements=[...])


@cotl.extract
def extract(model: Checkpoint) -> list[KnowledgeUnit] | ExtractOutput: ...


@cotl.join
def join(target: Checkpoint, units: list[BundleUnits], df: pd.DataFrame, N_replace: int = 2) -> JoinOutput | NotImproved: ...
```

`examples/cotl_rf.py` is the port of ICOM's logic: `extract` returns one unit per tree, `join` scores every
donor tree on the target's validation data, replaces the `N_replace` worst target trees with the best donor
trees and keeps the result only if its RMSE is strictly lower.

### The author API

- `dali_cotl(model_type=, name=None, dataset="csv", base_image=None, requirements=None, environment=None,
  enable_cache=False)` declares the pipeline and returns an object with two decorators. `model_type` is a short
  name (`rf_regressor`): the platform matches the pipeline to model versions by it.
- `@cotl.extract` registers `extract(model: Checkpoint)`. Return a list of `KnowledgeUnit(kind, data, meta)` or
  `ExtractOutput(units, feature_names=(), feature_schema_hash=None)`. `data` is any joblib-picklable object and
  `meta` a flat JSON dict that goes into the manifest (it cannot use the keys `index` and `kind`). Giving the
  feature names and hash lets `join` check that a bundle fits its target.
- `@cotl.join` registers `join(target, units, [dataset,] **your_parameters)` and **returns the ZenML pipeline**.
  The first two parameters are positional: the target `Checkpoint` and the list of `BundleUnits` (each has
  `bundle_id`, `source_model_uri`, `manifest`, `units`, `feature_names`, `feature_schema_hash`). The third is the
  loaded validation dataset, as for `@dali_pipeline`, unless `dataset=None`. The rest are your parameters, with
  defaults (the platform fills them from the run request). Nobody sees a URI, a bucket or the run contract.
- `join` returns `JoinOutput(model, checkpoint, metrics, baseline_metrics, replaced, unit_count)` when the
  candidate is better, or `NotImproved(baseline_metrics, candidate_metrics)`. `replaced` lists
  `Replacement(index, bundle_id, unit_index, target_rmse=None, donor_rmse=None)` for every unit of the merged
  model that came from a bundle and `unit_count` is the size of the merged model: the SDK builds `selection`
  and `provenance` of the result from them and checks them against the bundles of the run. `model` is an
  `ExportedModel`, `checkpoint` a `Checkpoint` whose file stem differs from the model's.
- The pipeline function is the one `@cotl.join` decorates. Give it the name you want in the pipeline spec
  (`examples/cotl_rf.py` calls it `join`).

Rebuilding the validation data is your job: join receives the whole dataset, so repeat the preprocessing and the
split of the training pipeline (a pipeline is one file), and take the split parameters (`test_size`) as `join`
parameters. Keep the two in step.

### What the decorator does

- Adds the reserved parameters of run contract v5. They are all optional but `run_name`, because a stage needs
  only some of them:

| Parameter | Type | Meaning |
| --- | --- | --- |
| `stage` | `str` | `extract`, `join` or `full` (default) |
| `target_model_uri` | `str \| None` | checkpoint URI of the target (join, full) |
| `source_model_uris` | `list[str]` | donor checkpoint URIs to extract (extract, full) |
| `bundle_ids` | `list[str]` | UUIDs of the bundles to write, one per source model, same order (extract, full) |
| `bundle_uris` | `list[str]` | manifest URIs of stored bundles to reuse (join, full) |
| `dataset_id`, `asset_id` | `str \| None` | the validation dataset (join, full), as in v4 |
| `dataspace_model_id` | `str \| None` | UUID of the new version (join, full) |
| `run_name`, `experiment_name` | `str` | as in v4 |

  These names are reserved for CoTL pipelines only. A training pipeline may still use them as hyperparameters.
- Checks the request against the stage before it reads or writes anything.
- Loads the checkpoints and bundles from the Data Lake and verifies size and the `sha256` of the object
  metadata (a bundle is `<bundle uuid>/units.joblib` and `<bundle uuid>/manifest.json`; at most 200 MiB, a warning
  above 100 MiB). A donor bundle must have the pipeline's `model_type`.
- Calls `extract` once per source model and `join` once, then publishes with the conditional put and read-back
  of `save_model`, in this order: bundles (units, then manifest), checkpoint, ONNX model, result. Validation of
  the result happens before the first upload, so a failed step never leaves a later one behind.
- The DAG has two steps whatever the stage (`cotl_run`, `save_cotl_result`): the stage and the lists are step
  inputs, not Python control flow. Only bytes and small values cross the step boundary.

### Result

`save_cotl_result` returns the `api_result`. Metric names follow the Data Space mapping of training results
(`rmse` becomes `model-rmse`).

```json
{
  "run_name": "...", "experiment_name": null, "status": "SUCCESS", "stage": "full", "outcome": "registered",
  "baseline_metrics": {"model-rmse": 6.1}, "metrics": {"model-rmse": 5.9},
  "model": {"dataspace_model_id": "...", "filename": "model.onnx", "datalake_uri": "s3://.../<uuid>/model.onnx", "datalake_size_bytes": 1, "media_type": "application/onnx", "sha256": "..."},
  "checkpoint": {"...": "same keys as model"},
  "bundles": [{"bundle_id": "...", "source_model_uri": "s3://...", "unit_count": 50,
               "units": {"filename": "units.joblib", "datalake_uri": "...", "datalake_size_bytes": 1, "media_type": "application/octet-stream", "sha256": "..."},
               "manifest": {"filename": "manifest.json", "...": "..."}}],
  "selection": {"replaced": [{"index": 7, "from_bundle_id": "...", "unit_index": 12, "target_rmse": 8.0, "donor_rmse": 5.1}], "retained": 48},
  "provenance": [{"index": 0, "origin": "target"}, {"index": 7, "origin": "bundle", "bundle_id": "...", "unit_index": 12}]
}
```

- `outcome` is `registered`, `not_improved` or `extracted` (stage `extract`).
- `model`, `checkpoint`, `selection` and `provenance` exist only for `registered`. `not_improved` carries both
  metric sets (`baseline_metrics` and `metrics`, the candidate's) and no model. `extract` has no metrics.
  `bundles` is absent when a join only reused stored bundles.
- `manifest.json`: `format_version` (1), `model_type`, `bundle_id`, `source_model_uri`, `feature_schema_hash`,
  `feature_names` and `units` (`index`, `kind` and the unit's `meta`).

### Spec

`parse_pipeline_source` reads `X = dali_cotl(...)` with `@X.extract` and `@X.join` statically. The pipeline dict
gains `kind: "cotl"`, `model_type` and `stages` (`["join", "extract"]`, only `["join"]` without an extract
function). Its `params` are the v5 reserved parameters, then your `join` parameters after the target, the units
and the dataset. Pipelines of any other kind have none of the three keys. `RESERVED_COTL`, `COTL_RESERVED_NAMES`
and `cotl_reserved_params()` expose the v5 set; `RESERVED` and `RESERVED_NAMES` stay the v4 set.

Security: bundles and checkpoints are loaded with joblib, which runs code. Only objects the platform hands
over are loaded, after the SHA-256 check.

## Configuration

Resolution order for each setting: step or worker environment, then the ZenML secret, then the SDK default.
The defaults are the 6G-DALI production values, so a pipeline needs no configuration on the production stack.

| Setting | Default | Secret |
| --- | --- | --- |
| `PIVEAU_HUB_URL` | `https://dataspace.6gdali.eu` | `dataspace` |
| `EDC_PROVIDER_URL` | `https://edc.dataspace.6gdali.eu` | `dataspace` |
| `EDC_CONSUMER_URL` | `https://edc.dataspace.6gdali.eu` | `dataspace` |
| `EDC_PROVIDER_ID` | `provider-facility` | `dataspace` |
| `DLAKE_BUCKET` | `6g-dali-models` | `datalake-model-storage` |

Keys exist only in secrets. `dataspace` holds `EDC_API_KEY`. `datalake-model-storage` holds
`DLAKE_ENDPOINT`, `DLAKE_ACCESS_KEY`, `DLAKE_SECRET_KEY` and optional `DLAKE_REGION` (default `us-east-1`).
Extra keys in these secrets are allowed. The `environment` argument of `@dali_pipeline` sets the step
environment, which wins over everything else.

Tuning, all optional environment variables: `EDC_API_KEY_HEADER` (default `X-Api-Key`), `DALI_TRANSFER_MODE`
(`push` default, or `pull`), `DALI_STAGING_BUCKET`, `DALI_STAGING_SIGN_ENDPOINT`, `DALI_POLL_TIMEOUT` (120),
`DALI_POLL_INTERVAL` (1), `DALI_REQUEST_TIMEOUT` (30), `DALI_DOWNLOAD_TIMEOUT` (300), `DALI_PRESIGN_SECONDS`
(900).

Staging and pull/push behave as in v0.1: in push mode the provider PUTs to a signed staging URL on the artifact
store, in pull mode the worker streams the provider's signed endpoint into staging. Publication uses a
conditional single PUT with SigV4 and path-style S3 and verifies the SHA-256 by reading the object back.
Identical retries succeed and different bytes at the same key raise a conflict.

## Retrieval and export helpers

| API | Output |
| --- | --- |
| `retrieve_dataset(dataset_id, asset_id=None)` | `DatasetFile`, any format, `.open("rb")` |
| `retrieve_csv`, `retrieve_tsv` | `DataFrame` |
| `retrieve_parquet` | `DataFrame` (needs the `parquet` extra) |
| `retrieve_jsonl` | `DataFrame`, one record per line |
| `retrieve_json` | the decoded JSON value |
| `export_sklearn_onnx(model, input_name=, feature_count=)` | `ExportedModel`, `model.onnx` |
| `export_torch_onnx(model, example_input)` (`torch` extra) | `ExportedModel`, dynamic batch axis |
| `ExportedModel.from_file(path)`, `.from_bytes(data)` | any format, default `model.onnx`, `application/onnx` |
| `Checkpoint.from_file(path)`, `.from_bytes(data)` | any format, default `checkpoint.bin`, `application/octet-stream` |
| `dump_joblib`, `load_joblib`, `dump_torch_state`, `load_torch_state` | checkpoint helpers |

`ExportedModel` holds the bytes in memory and publication is a single PUT. Choose a size that fits the worker
and the storage service.

## Pipeline spec parser

`dali_mlops/spec.py` is standard library only. It never executes code and does not import ZenML or the rest
of the package, so the SM vendors this single file.

```python
from dali_mlops.spec import parse_pipeline_source

parse_pipeline_source(text)
# {"pipelines": [{"name", "function", "sdk", "dataset_format",
#                 "resumable", "params": [{"name", "type", "required", "default", "reserved"}],
#                 "base_image", "requirements", "skip_build", "environment"}],
#  "errors": [str], "warnings": [str]}
```

It reads `@dali_pipeline(...)` and plain `@pipeline(settings={"docker": DockerSettings(...)}, environment=...)`,
literal values, simple module constants and `DockerSettings` held in a constant. `errors` holds syntax errors
and "no pipeline found". `warnings` holds unreadable values. `RESERVED_NAMES` and `reserved_params()` expose the
run contract (v4; see [Cooperative transfer learning](#cooperative-transfer-learning) for v5).

## Examples

`examples/random_forest.py` forecasts the next CPU percentage per container from telemetry (resumable with
`extra_trees` and `warm_start`, publishes training statistics), `examples/cotl_rf.py` is its cooperative transfer
learning pipeline, and `examples/epoch_mlp.py` is a torch network with per-epoch metrics and a
`state_dict` checkpoint (needs the `torch` extra). Both need only their ML logic. Run them locally against a
mocked Data Space and in-memory S3:

```bash
python -m pytest -q tests/test_example.py
```

On a real stack, log in, activate the stack and run `python -m examples.run --dataset-id ... --dataspace-model-id
<fresh uuid> --run-name ... [--base-model-uri s3://.../checkpoint.joblib]`.

## Migration from 0.3

Nothing to do. `TrainingOutput.stats`, `dali_cotl` and run contract v5 are opt-in. Pipelines written for 0.3.0
keep their signature, spec and result shape.

## Migration from 0.2

Nothing to do. `resumable` is opt-in. Install the `torch` extra to run the torch example's tests.

## Migration from 0.1

- ZenML is pinned to 0.94.6 (was 0.93.3).
- Replace the hand-written `@pipeline` signature and the `retrieve_*`/`save_model` calls with `@dali_pipeline`.
  The explicit form still works.
- `PIVEAU_HUB_URL` and `EDC_PROVIDER_ID` are no longer required in the worker environment.
- Metric names change. `rmse` was the only alias. Every other name is now kebab-cased and the common aliases
  map to Data Space names, so `mae` is reported as `model-mae` and `r2` as `model-r2`.
- `retrieve_parquet`, `retrieve_json` and `retrieve_jsonl` are implemented.
- `ExportedModel.from_file` and `from_bytes` default to `model.onnx` and `application/onnx`.
- `import dali_mlops` no longer imports ZenML until a name is used.

## Build and verify

```bash
python -m pip check
python -m pytest -q
python -m build
python -m twine check --strict dist/*
```

CI runs the same and installs the wheel into a clean environment to verify the public imports.
