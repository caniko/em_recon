"""Pipeline settings; spatial vectors use ZYX order throughout."""

from __future__ import annotations

from math import prod
from pathlib import Path
from typing import Annotated, Literal, Self, TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Index3: TypeAlias = tuple[int, int, int]
Length3: TypeAlias = tuple[float, float, float]
PositiveFloat: TypeAlias = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveInt: TypeAlias = Annotated[int, Field(gt=0)]
NonnegativeInt: TypeAlias = Annotated[int, Field(ge=0)]
Resolution: TypeAlias = tuple[PositiveFloat, PositiveFloat, PositiveFloat]
Shape: TypeAlias = tuple[PositiveInt, PositiveInt, PositiveInt]
StorageFormat: TypeAlias = Literal["zarr3", "precomputed"]
InputPlatform: TypeAlias = Literal["local", "bossdb", "webknossos", "s3"]
# SynDB UpstreamPlatform uses Rust serde's snake_case variant names.
UpstreamPlatform: TypeAlias = Literal[
    "boss_db",
    "web_knossos",
    "empiar",
    "brain_image_library",
    "bio_image_archive",
    "dvid",
    "cave",
    "open_organelle",
    "neuro_morpho",
    "cil",
]
Probability: TypeAlias = Annotated[float, Field(ge=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnisotropyConfig(Settings):
    voxel_resolution_nm: Resolution
    voxel_offset: Index3 = (0, 0, 0)

    def voxel_volume_nm3(self) -> float:
        return prod(self.voxel_resolution_nm)

    def physical_size_nm(self, shape: Index3) -> Length3:
        z, y, x = shape
        dz, dy, dx = self.voxel_resolution_nm
        return z * dz, y * dy, x * dx

    def anisotropy_ratio(self) -> float:
        return max(self.voxel_resolution_nm) / min(self.voxel_resolution_nm)


class IOConfig(Settings):
    format: StorageFormat = "zarr3"
    sharded: bool = True
    shard_shape: Shape = (64, 256, 256)
    chunk_shape: Shape = (32, 128, 128)
    codec: Literal["zstd", "gzip", "raw"] = "zstd"
    zstd_level: Annotated[int, Field(ge=-131072, le=22)] = 3
    use_gds: bool = False
    prefetch_workers: PositiveInt = 2
    pin_memory: bool = True
    input_platform: InputPlatform = "local"
    release_platform: UpstreamPlatform = "boss_db"

    @model_validator(mode="after")
    def validate_shards(self) -> Self:
        if (
            self.format == "zarr3"
            and self.sharded
            and any(
                shard % chunk
                for shard, chunk in zip(self.shard_shape, self.chunk_shape, strict=True)
            )
        ):
            raise ValueError("each shard dimension must be a multiple of the chunk dimension")
        return self


class HardwareConfig(Settings):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    orchestrator: Literal["local", "k8s_indexed", "ray"] = "local"
    max_in_flight_chunks: PositiveInt = 8
    rmm_pool_enabled: bool = True
    rmm_initial_pool_size_mb: PositiveInt | None = None
    dshm_budget_gib: PositiveFloat = 8.0
    num_cpu_workers: PositiveInt = 4
    num_gpu_workers: NonnegativeInt = 1


class SegmentationConfig(Settings):
    halo_zyx: tuple[NonnegativeInt, NonnegativeInt, NonnegativeInt] = (2, 16, 16)
    model_window_shape: Shape = (24, 96, 96)
    use_torch_compile: bool = False
    mode: Literal["neurite_aff_lsd", "organelle_continuous"] = "neurite_aff_lsd"
    organelle_channels: PositiveInt = 1
    organelle_kind: Literal["sdf", "logits"] = "sdf"


class AgglomerationConfig(Settings):
    affinity_threshold: Probability = 0.5


class MeshingConfig(Settings):
    target_face_fraction: Annotated[float, Field(gt=0, le=1)] = 1.0


class SkeletonConfig(Settings):
    min_branch_length_nm: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0


class QCConfig(Settings):
    max_defect_fraction: Probability = 0.05


class PipelineConfig(Settings):
    anisotropy: AnisotropyConfig
    io: IOConfig = Field(default_factory=IOConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    agglomeration: AgglomerationConfig = Field(default_factory=AgglomerationConfig)
    meshing: MeshingConfig = Field(default_factory=MeshingConfig)
    skeleton: SkeletonConfig = Field(default_factory=SkeletonConfig)
    qc: QCConfig = Field(default_factory=QCConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        with Path(path).open(encoding="utf-8") as source:
            return cls.model_validate(yaml.safe_load(source))

    def to_yaml(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as target:
            yaml.safe_dump(self.model_dump(mode="json"), target, sort_keys=False)
