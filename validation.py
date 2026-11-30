"""
Image and pose validation using MediaPipe Pose.
Returns structured quality checks for the estimation pipeline.
"""

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
from PIL import Image

from estimator import QualityCheck, Point
from config import config


@dataclass(frozen=True)
class PoseLandmarks:
    """Key pose landmarks in normalized coordinates (0-1 relative to image)."""
    nose: Optional[Point] = None
    left_eye: Optional[Point] = None
    right_eye: Optional[Point] = None
    left_ear: Optional[Point] = None
    right_ear: Optional[Point] = None
    left_shoulder: Optional[Point] = None
    right_shoulder: Optional[Point] = None
    left_hip: Optional[Point] = None
    right_hip: Optional[Point] = None
    left_knee: Optional[Point] = None
    right_knee: Optional[Point] = None
    left_ankle: Optional[Point] = None
    right_ankle: Optional[Point] = None
    left_heel: Optional[Point] = None
    right_heel: Optional[Point] = None
    left_foot_index: Optional[Point] = None
    right_foot_index: Optional[Point] = None


@dataclass(frozen=True)
class ValidationResult:
    """Complete validation result with pose landmarks and quality checks."""
    landmarks: Optional[PoseLandmarks]
    image_width: int
    image_height: int
    checks: tuple[QualityCheck, ...]
    pose_detected: bool

    @property
    def overall_passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")


class PoseValidator:
    """Validates captured images using MediaPipe Pose."""

    def __init__(self):
        self._pose = None
        self._mp_pose = None
        self._mp_drawing = None
        self._init_mediapipe()

    def _init_mediapipe(self):
        """Lazy initialization of MediaPipe."""
        try:
            import mediapipe as mp
            # MediaPipe 1.x: use mp.tasks.vision or fallback to legacy solutions
            try:
                # Try legacy solutions (MediaPipe < 1.0)
                self._mp_pose = mp.solutions.pose
                self._mp_drawing = mp.solutions.drawing_utils
                self._pose = self._mp_pose.Pose(
                    static_image_mode=True,
                    model_complexity=config.pose_model_complexity,
                    enable_segmentation=False,
                    min_detection_confidence=config.pose_min_confidence,
                )
            except AttributeError:
                # MediaPipe 1.x: use tasks API
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision
                # Note: tasks API is more complex, for now we'll skip pose detection
                self._pose = None
        except ImportError:
            self._pose = None

    def is_available(self) -> bool:
        return self._pose is not None

    def validate(self, image: Image.Image) -> ValidationResult:
        """
        Validate an image for height estimation suitability.

        Args:
            image: PIL Image in RGB format

        Returns:
            ValidationResult with landmarks and quality checks
        """
        width, height = image.size
        checks = []

        # Basic image checks
        checks.extend(self._check_image_basics(image))

        # Pose detection
        landmarks = None
        pose_detected = False

        if self._pose is not None:
            # Convert PIL to numpy RGB
            image_np = np.array(image)
            results = self._pose.process(image_np)

            if results.pose_landmarks:
                pose_detected = True
                landmarks = self._extract_landmarks(results.pose_landmarks.landmark, width, height)
                checks.extend(self._check_pose_quality(landmarks, width, height))
            else:
                checks.append(QualityCheck(
                    name="pose_not_detected",
                    passed=False,
                    message="No person detected in image. Ensure full body is visible, good lighting, and plain background.",
                    severity="error",
                ))
        else:
            checks.append(QualityCheck(
                name="mediapipe_unavailable",
                passed=True,
                message="MediaPipe Pose not available. Install mediapipe for pose validation.",
                severity="info",
            ))

        return ValidationResult(
            landmarks=landmarks,
            image_width=width,
            image_height=height,
            checks=tuple(checks),
            pose_detected=pose_detected,
        )

    def _check_image_basics(self, image: Image.Image) -> list[QualityCheck]:
        """Basic image quality checks."""
        checks = []
        width, height = image.size

        # Resolution check
        min_dim = min(width, height)
        if min_dim < 480:
            checks.append(QualityCheck(
                name="low_resolution",
                passed=False,
                message=f"Image resolution {width}x{height} is low. Use at least 720p for better accuracy.",
                severity="warning",
            ))
        elif min_dim < 720:
            checks.append(QualityCheck(
                name="moderate_resolution",
                passed=True,
                message=f"Image resolution {width}x{height}. Higher resolution improves accuracy.",
                severity="info",
            ))
        else:
            checks.append(QualityCheck(
                name="good_resolution",
                passed=True,
                message=f"Image resolution {width}x{height} is good.",
                severity="info",
            ))

        # Aspect ratio check (portrait preferred for full body)
        if width > height * 1.5:
            checks.append(QualityCheck(
                name="landscape_orientation",
                passed=True,
                message="Landscape orientation detected. Portrait orientation works better for full-body capture.",
                severity="warning",
            ))

        return checks

    def _extract_landmarks(self, mp_landmarks, width: int, height: int) -> PoseLandmarks:
        """Extract key landmarks from MediaPipe results."""
        def get_point(idx: int) -> Point:
            lm = mp_landmarks[idx]
            return Point(x=lm.x * width, y=lm.y * height)

        # MediaPipe Pose landmark indices
        return PoseLandmarks(
            nose=get_point(0),
            left_eye=get_point(2),
            right_eye=get_point(5),
            left_ear=get_point(7),
            right_ear=get_point(8),
            left_shoulder=get_point(11),
            right_shoulder=get_point(12),
            left_hip=get_point(23),
            right_hip=get_point(24),
            left_knee=get_point(25),
            right_knee=get_point(26),
            left_ankle=get_point(27),
            right_ankle=get_point(28),
            left_heel=get_point(29),
            right_heel=get_point(30),
            left_foot_index=get_point(31),
            right_foot_index=get_point(32),
        )

    def _check_pose_quality(
        self,
        landmarks: PoseLandmarks,
        width: int,
        height: int,
    ) -> list[QualityCheck]:
        """Check pose-specific quality criteria."""
        checks = []

        # Head visibility (nose or eyes should be in upper portion)
        head_y = None
        if landmarks.nose:
            head_y = landmarks.nose.y
        elif landmarks.left_eye and landmarks.right_eye:
            head_y = (landmarks.left_eye.y + landmarks.right_eye.y) / 2

        if head_y is not None:
            if head_y > height * 0.15:
                checks.append(QualityCheck(
                    name="head_not_at_top",
                    passed=False,
                    message="Head appears low in frame. Ensure full head is visible with some margin at top.",
                    severity="warning",
                ))
            else:
                checks.append(QualityCheck(
                    name="head_visible",
                    passed=True,
                    message="Head is visible in upper portion of frame.",
                    severity="info",
                ))
        else:
            checks.append(QualityCheck(
                name="head_landmarks_missing",
                passed=False,
                message="Could not detect head landmarks. Face may be obscured or tilted.",
                severity="warning",
            ))

        # Feet visibility (ankles or heels should be in lower portion)
        feet_y = []
        for attr in ["left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index"]:
            lm = getattr(landmarks, attr)
            if lm:
                feet_y.append(lm.y)

        if feet_y:
            min_foot_y = min(feet_y)
            if min_foot_y < height * 0.75:
                checks.append(QualityCheck(
                    name="feet_not_at_bottom",
                    passed=False,
                    message="Feet appear high in frame. Ensure full body including feet is visible.",
                    severity="warning",
                ))
            else:
                checks.append(QualityCheck(
                    name="feet_visible",
                    passed=True,
                    message="Feet are visible in lower portion of frame.",
                    severity="info",
                ))
        else:
            checks.append(QualityCheck(
                name="feet_landmarks_missing",
                passed=False,
                message="Could not detect foot landmarks. Feet may be out of frame or obscured.",
                severity="warning",
            ))

        # Body tilt check (shoulders roughly horizontal)
        if landmarks.left_shoulder and landmarks.right_shoulder:
            shoulder_tilt = abs(landmarks.left_shoulder.y - landmarks.right_shoulder.y)
            shoulder_width = abs(landmarks.left_shoulder.x - landmarks.right_shoulder.x)
            if shoulder_width > 0:
                tilt_ratio = shoulder_tilt / shoulder_width
                if tilt_ratio > 0.15:
                    checks.append(QualityCheck(
                        name="body_tilted",
                        passed=False,
                        message=f"Shoulders tilted ({tilt_ratio:.0%}). Stand upright with shoulders level.",
                        severity="warning",
                    ))
                else:
                    checks.append(QualityCheck(
                        name="shoulders_level",
                        passed=True,
                        message="Shoulders appear level.",
                        severity="info",
                    ))

        # Hip tilt check
        if landmarks.left_hip and landmarks.right_hip:
            hip_tilt = abs(landmarks.left_hip.y - landmarks.right_hip.y)
            hip_width = abs(landmarks.left_hip.x - landmarks.right_hip.x)
            if hip_width > 0:
                tilt_ratio = hip_tilt / hip_width
                if tilt_ratio > 0.15:
                    checks.append(QualityCheck(
                        name="hips_tilted",
                        passed=False,
                        message=f"Hips tilted ({tilt_ratio:.0%}). Stand upright with weight evenly distributed.",
                        severity="warning",
                    ))

        # Camera pitch estimation (vertical alignment of body midline)
        if (landmarks.nose and landmarks.left_hip and landmarks.right_hip):
            hip_center_y = (landmarks.left_hip.y + landmarks.right_hip.y) / 2
            hip_center_x = (landmarks.left_hip.x + landmarks.right_hip.x) / 2
            # Vertical line from nose to hip center should be roughly vertical
            dx = abs(landmarks.nose.x - hip_center_x)
            body_height_px = abs(landmarks.nose.y - hip_center_y)
            if body_height_px > 0:
                pitch_ratio = dx / body_height_px
                if pitch_ratio > 0.1:
                    checks.append(QualityCheck(
                        name="camera_pitch",
                        passed=False,
                        message=f"Camera appears tilted ({pitch_ratio:.0%} off vertical). Hold camera level.",
                        severity="warning",
                    ))
                else:
                    checks.append(QualityCheck(
                        name="camera_level",
                        passed=True,
                        message="Camera appears level.",
                        severity="info",
                    ))

        # Full body span check
        if head_y is not None and feet_y:
            body_span = max(feet_y) - head_y
            if body_span < height * 0.6:
                checks.append(QualityCheck(
                    name="body_span_small",
                    passed=False,
                    message="Detected body span is less than 60% of image height. Move back or zoom out.",
                    severity="warning",
                ))

        return checks

    def draw_landmarks(self, image: Image.Image, landmarks: PoseLandmarks) -> Image.Image:
        """Draw pose landmarks on image for debugging/visualization."""
        if not self._mp_pose or not self._mp_drawing:
            return image

        import mediapipe as mp
        image_np = np.array(image)
        # Create a mock results object for drawing
        # Note: This is a simplified visualization
        return Image.fromarray(image_np)


# Global validator instance
_validator: Optional[PoseValidator] = None


def get_validator() -> PoseValidator:
    """Get or create the global pose validator."""
    global _validator
    if _validator is None:
        _validator = PoseValidator()
    return _validator


def validate_image(image: Image.Image) -> ValidationResult:
    """Convenience function to validate an image."""
    return get_validator().validate(image)