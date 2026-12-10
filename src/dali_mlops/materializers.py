"""ZenML materializers that use the active artifact store."""

from dataclasses import asdict
import json
import pickle

from zenml.materializers.base_materializer import BaseMaterializer

from .types import Checkpoint, CotlOutcome, DatasetFile, ExportedModel


class DatasetFileMaterializer(BaseMaterializer):
    ASSOCIATED_TYPES = (DatasetFile,)

    def save(self, data: DatasetFile) -> None:
        with self.artifact_store.open(f"{self.uri}/dataset.json", "w") as stream:
            json.dump(asdict(data), stream)

    def load(self, data_type: type[DatasetFile]) -> DatasetFile:
        with self.artifact_store.open(f"{self.uri}/dataset.json", "r") as stream:
            return data_type(**json.load(stream))


class ExportedModelMaterializer(BaseMaterializer):
    ASSOCIATED_TYPES = (ExportedModel,)

    def save(self, data: ExportedModel) -> None:
        # The payload uses a fixed artifact path so any valid model filename is supported.
        with self.artifact_store.open(f"{self.uri}/payload.bin", "wb") as stream:
            stream.write(data.data)
        with self.artifact_store.open(f"{self.uri}/export.json", "w") as stream:
            json.dump({"filename": data.filename, "media_type": data.media_type}, stream)

    def load(self, data_type: type[ExportedModel]) -> ExportedModel:
        with self.artifact_store.open(f"{self.uri}/export.json", "r") as stream:
            metadata = json.load(stream)
        with self.artifact_store.open(f"{self.uri}/payload.bin", "rb") as stream:
            return data_type(data=stream.read(), **metadata)


class CheckpointMaterializer(BaseMaterializer):
    """Stores a Checkpoint, or None for a run that starts from scratch."""

    ASSOCIATED_TYPES = (Checkpoint, type(None))

    def save(self, data: Checkpoint | None) -> None:
        if data is None:
            with self.artifact_store.open(f"{self.uri}/checkpoint.json", "w") as stream:
                json.dump(None, stream)
            return
        with self.artifact_store.open(f"{self.uri}/payload.bin", "wb") as stream:
            stream.write(data.data)
        with self.artifact_store.open(f"{self.uri}/checkpoint.json", "w") as stream:
            json.dump({"filename": data.filename, "media_type": data.media_type}, stream)

    def load(self, data_type: type) -> Checkpoint | None:
        with self.artifact_store.open(f"{self.uri}/checkpoint.json", "r") as stream:
            metadata = json.load(stream)
        if metadata is None:
            return None
        with self.artifact_store.open(f"{self.uri}/payload.bin", "rb") as stream:
            return Checkpoint(data=stream.read(), **metadata)


class CotlOutcomeMaterializer(BaseMaterializer):
    """The outcome of a CoTL run: dataclasses of bytes written by the SDK itself, never untrusted input."""

    ASSOCIATED_TYPES = (CotlOutcome,)

    def save(self, data: CotlOutcome) -> None:
        with self.artifact_store.open(f"{self.uri}/outcome.pkl", "wb") as stream:
            pickle.dump(data, stream)

    def load(self, data_type: type[CotlOutcome]) -> CotlOutcome:
        with self.artifact_store.open(f"{self.uri}/outcome.pkl", "rb") as stream:
            return pickle.load(stream)
