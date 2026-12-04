"""Stage 2: volumetric segmentation and defect masking."""

from em_recon.segmentation.defect_mask import DefectMasker
from em_recon.segmentation.inference import (
    InferenceResult,
    InferenceTelemetry,
    SlidingWindowInferer,
    hann_window_3d,
)
from em_recon.segmentation.models import (
    AnalyticalEMPredictor,
    PredictorProtocol,
    ResidualUNet3D,
    build_torch_residual_unet3d,
)

__all__ = [
    "AnalyticalEMPredictor",
    "DefectMasker",
    "InferenceResult",
    "InferenceTelemetry",
    "PredictorProtocol",
    "ResidualUNet3D",
    "SlidingWindowInferer",
    "build_torch_residual_unet3d",
    "hann_window_3d",
]
