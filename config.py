"""
Configuration and privacy settings for the height estimator app.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ReferenceObject:
    """Known reference objects for scale calibration."""
    name: str
    width_mm: float
    height_mm: float
    description: str


# Default reference objects (ISO ID-1 card is credit card size)
REFERENCE_OBJECTS: dict[str, ReferenceObject] = {
    "iso_card": ReferenceObject(
        name="ISO ID-1 Card (Credit Card)",
        width_mm=85.60,
        height_mm=53.98,
        description="Standard credit/debit card size. Place horizontally at foot level against the wall.",
    ),
    "a4_paper": ReferenceObject(
        name="A4 Paper",
        width_mm=210.0,
        height_mm=297.0,
        description="Standard A4 sheet. Place vertically at foot level against the wall.",
    ),
    "a4_landscape": ReferenceObject(
        name="A4 Paper (Landscape)",
        width_mm=297.0,
        height_mm=210.0,
        description="Standard A4 sheet horizontal. Place horizontally at foot level against the wall.",
    ),
}


@dataclass
class AppConfig:
    """Application configuration with privacy controls."""
    # Privacy: when True, captured images may be saved to disk
    allow_image_save: bool = False
    # Privacy: when True, images may be uploaded/transmitted
    allow_image_upload: bool = False
    # Default reference object key
    default_reference: str = "iso_card"
    # MediaPipe pose model complexity (0=lite, 1=full, 2=heavy)
    pose_model_complexity: int = 1
    # Minimum confidence for pose landmarks to be considered valid
    pose_min_confidence: float = 0.5
    # Max image dimension for processing (downscale for performance)
    max_image_dimension: int = 1280
    # UI: default unit system
    default_units: Literal["metric", "imperial"] = "metric"
    # Camera: prefer rear camera (environment) by default
    prefer_rear_camera: bool = True


# Global config instance (can be overridden for testing)
config = AppConfig()


def get_reference_object(key: str) -> ReferenceObject:
    """Get reference object by key, fallback to default."""
    return REFERENCE_OBJECTS.get(key, REFERENCE_OBJECTS[config.default_reference])