"""
Core estimation logic: pure functions and dataclasses, no Streamlit dependencies.
Implements reference-object scale method for height estimation.
"""

from dataclasses import dataclass
from math import hypot
from typing import Literal, Optional

from config import get_reference_object, ReferenceObject
from units import Height, UnitSystem


@dataclass(frozen=True)
class Point:
    """2D point in image pixel coordinates."""
    x: float
    y: float

    def distance_to(self, other: "Point") -> float:
        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class ReferenceMark:
    """User-marked points on the reference object."""
    point1: Point
    point2: Point
    known_length_mm: float  # The actual physical distance between point1 and point2

    @property
    def pixel_length(self) -> float:
        return self.point1.distance_to(self.point2)

    @property
    def scale_mm_per_pixel(self) -> float:
        """Millimeters per pixel (scale factor)."""
        if self.pixel_length == 0:
            raise ValueError("Reference points cannot be identical")
        return self.known_length_mm / self.pixel_length


@dataclass(frozen=True)
class BodyMark:
    """User-marked points on the person's body."""
    crown: Point   # Top of head
    sole: Point    # Bottom of foot (heel or toe, whichever is lower in image)

    @property
    def pixel_height(self) -> float:
        return self.crown.distance_to(self.sole)


@dataclass(frozen=True)
class QualityCheck:
    """Individual quality check result."""
    name: str
    passed: bool
    message: str
    severity: Literal["error", "warning", "info"]


@dataclass(frozen=True)
class QualityReport:
    """Aggregated quality assessment."""
    checks: tuple[QualityCheck, ...]

    @property
    def overall_passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def rating(self) -> Literal["good", "fair", "poor"]:
        errors = sum(1 for c in self.checks if not c.passed and c.severity == "error")
        warnings = sum(1 for c in self.checks if not c.passed and c.severity == "warning")
        if errors == 0 and warnings == 0:
            return "good"
        if errors == 0 and warnings <= 3:
            return "fair"
        return "poor"

    @property
    def failed_checks(self) -> tuple[QualityCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)


@dataclass(frozen=True)
class EstimationResult:
    """Complete height estimation result with quality metadata."""
    height: Height
    quality: QualityReport
    reference_used: ReferenceObject
    scale_mm_per_pixel: float
    reference_pixel_length: float
    body_pixel_height: float
    label: str = "Reference-based estimate (not validated)"

    def format_height(self, system: UnitSystem, precision: int = 1) -> str:
        return self.height.format(system, precision)

    def format_detailed(self, system: UnitSystem, precision: int = 1) -> str:
        return self.height.format_detailed(system, precision)


class Estimator:
    """Height estimator using reference-object scale method."""

    def __init__(self, reference: Optional[ReferenceObject] = None, reference_key: str = "iso_card"):
        self.reference = reference or get_reference_object(reference_key)
        self.reference_key = reference_key

    def estimate(
        self,
        ref_mark: ReferenceMark,
        body_mark: BodyMark,
        pose_checks: Optional[list[QualityCheck]] = None,
    ) -> EstimationResult:
        """
        Estimate height from user-marked points.

        Args:
            ref_mark: Two points marked on the reference object with known physical distance
            body_mark: Crown and sole points marked on the person
            pose_checks: Optional additional quality checks from pose validation

        Returns:
            EstimationResult with height, quality report, and metadata
        """
        # Build quality checks first (includes identical points check)
        checks = list(self._basic_checks(ref_mark, body_mark))
        if pose_checks:
            checks.extend(pose_checks)

        quality = QualityReport(checks=tuple(checks))

        # If critical errors (identical points), return early with zero height
        if not quality.overall_passed:
            return EstimationResult(
                height=Height(mm=0.0),
                quality=quality,
                reference_used=self.reference,
                scale_mm_per_pixel=0.0,
                reference_pixel_length=ref_mark.pixel_length,
                body_pixel_height=body_mark.pixel_height,
            )

        # Calculate scale from reference
        scale = ref_mark.scale_mm_per_pixel

        # Calculate body height in pixels
        body_px_height = body_mark.pixel_height

        # Convert to millimeters
        height_mm = body_px_height * scale
        height = Height(mm=height_mm)

        return EstimationResult(
            height=height,
            quality=quality,
            reference_used=self.reference,
            scale_mm_per_pixel=scale,
            reference_pixel_length=ref_mark.pixel_length,
            body_pixel_height=body_px_height,
        )

    def _basic_checks(self, ref_mark: ReferenceMark, body_mark: BodyMark) -> list[QualityCheck]:
        """Basic geometric sanity checks."""
        checks = []

        # Reference length sanity
        ref_px = ref_mark.pixel_length
        if ref_px < 20:
            checks.append(QualityCheck(
                name="reference_too_small",
                passed=False,
                message=f"Reference object spans only {ref_px:.0f} pixels. Mark points farther apart or move closer.",
                severity="error",
            ))
        elif ref_px < 50:
            checks.append(QualityCheck(
                name="reference_small",
                passed=True,
                message=f"Reference object spans {ref_px:.0f} pixels. Accuracy improves with larger reference.",
                severity="warning",
            ))
        else:
            checks.append(QualityCheck(
                name="reference_size_ok",
                passed=True,
                message=f"Reference object spans {ref_px:.0f} pixels.",
                severity="info",
            ))

        # Body height sanity
        body_px = body_mark.pixel_height
        if body_px < 100:
            checks.append(QualityCheck(
                name="body_too_small",
                passed=False,
                message=f"Body height spans only {body_px:.0f} pixels. Stand closer or ensure full body is in frame.",
                severity="error",
            ))
        elif body_px < 300:
            checks.append(QualityCheck(
                name="body_small",
                passed=True,
                message=f"Body height spans {body_px:.0f} pixels. Better accuracy with larger image.",
                severity="warning",
            ))
        else:
            checks.append(QualityCheck(
                name="body_size_ok",
                passed=True,
                message=f"Body height spans {body_px:.0f} pixels.",
                severity="info",
            ))

        # Aspect ratio sanity (height should be roughly 3-5x reference for a card at feet)
        if ref_px > 0:
            ratio = body_px / ref_px
            if ratio < 2.5:
                checks.append(QualityCheck(
                    name="implausible_ratio_low",
                    passed=False,
                    message=f"Body-to-reference ratio is {ratio:.1f}x (expected 3-5x for card at feet). Check reference placement.",
                    severity="warning",
                ))
            elif ratio > 8:
                checks.append(QualityCheck(
                    name="implausible_ratio_high",
                    passed=False,
                    message=f"Body-to-reference ratio is {ratio:.1f}x (expected 3-5x). Check reference placement or body marking.",
                    severity="warning",
                ))
            else:
                checks.append(QualityCheck(
                    name="ratio_plausible",
                    passed=True,
                    message=f"Body-to-reference ratio {ratio:.1f}x is plausible.",
                    severity="info",
                ))

        # Click precision: points should not be identical
        if ref_mark.point1.x == ref_mark.point2.x and ref_mark.point1.y == ref_mark.point2.y:
            checks.append(QualityCheck(
                name="reference_points_identical",
                passed=False,
                message="Reference points are identical. Mark two distinct points on the reference object.",
                severity="error",
            ))

        if body_mark.crown.x == body_mark.sole.x and body_mark.crown.y == body_mark.sole.y:
            checks.append(QualityCheck(
                name="body_points_identical",
                passed=False,
                message="Crown and sole points are identical. Mark two distinct points.",
                severity="error",
            ))

        return checks


def create_reference_mark(
    point1: Point,
    point2: Point,
    reference: Optional[ReferenceObject] = None,
    reference_key: str = "iso_card",
    use_width: bool = True,
) -> ReferenceMark:
    """Factory to create a ReferenceMark with the correct known length."""
    ref = reference or get_reference_object(reference_key)
    known_length = ref.width_mm if use_width else ref.height_mm
    return ReferenceMark(point1=point1, point2=point2, known_length_mm=known_length)


def create_body_mark(crown: Point, sole: Point) -> BodyMark:
    """Factory to create a BodyMark."""
    return BodyMark(crown=crown, sole=sole)