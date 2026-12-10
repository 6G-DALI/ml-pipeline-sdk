# Changelog

## Unreleased

- Pin `scikit-learn<1.10` in the `example` extra, the RF examples and the README: scikit-learn 1.10 removed `PassiveAggressiveClassifier`, which skl2onnx 1.20 still imports, so every ONNX export of a forest failed with a fresh install (CI and any pipeline image built after the release of 1.10). Lift the pin when skl2onnx supports 1.10.

## 0.4.0

- Cooperative transfer learning: `dali_cotl(model_type=, ...)` with `@cotl.extract` and `@cotl.join`. The author
  writes only the two functions; the decorator adds the reserved parameters of run contract v5 (`stage`,
  `target_model_uri`, `source_model_uris`, `bundle_ids`, `bundle_uris`, `dataset_id`, `asset_id`,
  `dataspace_model_id`, `run_name`, `experiment_name`), loads and verifies checkpoints and bundles, and publishes
  bundles, checkpoint, ONNX and result in that order with the conditional put and read-back of `save_model`.
- New types `KnowledgeUnit`, `ExtractOutput`, `BundleUnits`, `JoinOutput`, `Replacement`, `NotImproved`, and the
  ZenML steps `cotl_run` and `save_cotl_result`. The result has `stage`, `outcome` (`registered`, `not_improved`,
  `extracted`), `baseline_metrics`, `bundles`, `selection` and `provenance`.
- Spec parser: reads `dali_cotl` files (`kind: "cotl"`, `model_type`, `stages`). New `RESERVED_COTL`,
  `COTL_RESERVED_NAMES`, `COTL_STAGES`, `cotl_reserved_params()`. `RESERVED` and `RESERVED_NAMES` are unchanged and
  training pipelines may keep using the v5 names as hyperparameters.
- Training statistics: `TrainingOutput.stats` (optional, last field) is published as
  `api_result["training_stats"]`. Helpers `feature_schema_hash`, `schema_hash_of`, `training_stats` in
  `dali_mlops.stats`. Results without stats keep their shape.
- `load_object` generalises `load_base` (same checks and messages for the base checkpoint).
- Examples: `examples/cotl_rf.py` (port of ICOM's logic); `random_forest.py` and `resumable_rf.py` publish
  statistics (`resumable_rf.py` pins `6g-dali-mlops==0.4.0`).
- Tests check that a forest with replaced trees exports to ONNX with the same predictions (needs `onnxruntime`,
  now in the `test` extra).
- Pipelines written for 0.3.0 are unchanged.

## 0.3.0

- Resume from a previous version: `@dali_pipeline(resumable=True)`. The function takes
  `base: Checkpoint | None = None` after the dataset and returns `TrainingOutput(..., checkpoint=...)`.
- New reserved parameter `base_model_uri` (run contract v4), declared only by resumable pipelines. The decorator
  downloads the checkpoint from the Data Lake and verifies size and SHA-256 (`load_base`).
- Results of resumable pipelines gain `checkpoint` and `base_model_uri`. Publication order: checkpoint, ONNX,
  result. A checkpoint with the same file stem as the model is rejected. A checkpoint above 500 MiB logs a warning.
- `Checkpoint` type and its materializer; helpers `dump_joblib`, `load_joblib`, `dump_torch_state`,
  `load_torch_state`.
- Spec parser: `resumable` flag in the pipeline output, `base_model_uri` in `RESERVED` (new `resumable` key on
  each entry), `reserved_params(has_dataset, resumable)`.
- Examples: `random_forest.py` is resumable (`extra_trees`, `warm_start`), `epoch_mlp.py` is a torch network
  with a `state_dict` checkpoint.
- `examples/resumable_rf.py`: the resumable random forest as a ready-to-upload pipeline named `resumable_rf`
  (pins `6g-dali-mlops==0.3.0`).
- `examples/hpo_rf.py`: hyperparameter search of the same forest for the HPO platform (`hpo_sdk` decorators,
  objective `val_mae` on a validation slice of the training window).
- Pipelines written for 0.2.0 are unchanged.

## 0.2.0

- `@dali_pipeline`, static spec parser, Data Space metric names, ZenML 0.94.6.
