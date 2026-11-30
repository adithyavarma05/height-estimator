"""
Unit tests for estimator.py — pure functions, no Streamlit dependencies.
"""

import pytest
from math import isclose

from estimator import (
    Point,
    ReferenceMark,
    BodyMark,
    QualityCheck,
    QualityReport,
    Estimator,
    create_reference_mark,
    create_body_mark,
)
from units import Height, UnitSystem, parse_height_input
from config import REFERENCE_OBJECTS


class TestPoint:
    def test_distance(self):
        p1 = Point(0, 0)
        p2 = Point(3, 4)
        assert p1.distance_to(p2) == 5.0

    def test_distance_zero(self):
        p = Point(10, 20)
        assert p.distance_to(p) == 0.0


class TestReferenceMark:
    def test_scale_calculation(self):
        # 100px reference = 85.6mm (ISO card width)
        mark = ReferenceMark(Point(0, 0), Point(100, 0), known_length_mm=85.6)
        assert isclose(mark.pixel_length, 100.0)
        assert isclose(mark.scale_mm_per_pixel, 0.856)

    def test_identical_points_raises(self):
        mark = ReferenceMark(Point(0, 0), Point(0, 0), known_length_mm=85.6)
        with pytest.raises(ValueError):
            _ = mark.scale_mm_per_pixel


class TestBodyMark:
    def test_pixel_height(self):
        mark = BodyMark(Point(100, 100), Point(100, 500))
        assert mark.pixel_height == 400.0


class TestQualityReport:
    def test_all_passed_good(self):
        checks = (
            QualityCheck("a", True, "ok", "info"),
            QualityCheck("b", True, "ok", "info"),
        )
        report = QualityReport(checks=checks)
        assert report.overall_passed
        assert report.rating == "good"

    def test_one_warning_fair(self):
        checks = (
            QualityCheck("a", True, "ok", "info"),
            QualityCheck("b", False, "warn", "warning"),
        )
        report = QualityReport(checks=checks)
        assert report.overall_passed
        assert report.rating == "fair"

    def test_one_error_poor(self):
        checks = (
            QualityCheck("a", False, "err", "error"),
            QualityCheck("b", True, "ok", "info"),
        )
        report = QualityReport(checks=checks)
        assert not report.overall_passed
        assert report.rating == "poor"

    def test_multiple_warnings_fair(self):
        checks = tuple(QualityCheck(f"w{i}", False, "warn", "warning") for i in range(3))
        report = QualityReport(checks=checks)
        assert report.overall_passed
        assert report.rating == "fair"

    def test_four_warnings_poor(self):
        checks = tuple(QualityCheck(f"w{i}", False, "warn", "warning") for i in range(4))
        report = QualityReport(checks=checks)
        assert report.overall_passed
        assert report.rating == "poor"


class TestEstimator:
    def setup_method(self):
        self.estimator = Estimator(reference_key="iso_card")

    def test_basic_estimation(self):
        # Card width 85.6mm spans 100px
        # Body height 1700px -> 1700 * 0.856 = 1455.2mm = 145.5cm
        ref_mark = create_reference_mark(
            Point(0, 0), Point(100, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 1700))

        result = self.estimator.estimate(ref_mark, body_mark)

        assert isclose(result.height.mm, 1455.2, rel_tol=1e-3)
        assert isclose(result.scale_mm_per_pixel, 0.856)
        assert result.reference_used.width_mm == 85.60

    def test_estimation_with_a4_paper(self):
        estimator = Estimator(reference_key="a4_paper")
        # A4 height 297mm spans 200px
        # Body 1800px -> 1800 * (297/200) = 2673mm = 267.3cm
        ref_mark = create_reference_mark(
            Point(0, 0), Point(0, 200),
            reference_key="a4_paper",
            use_width=False,  # use height
        )
        body_mark = create_body_mark(Point(100, 100), Point(100, 1900))

        result = estimator.estimate(ref_mark, body_mark)

        expected_scale = 297.0 / 200.0  # 1.485 mm/px
        expected_height_mm = 1800 * expected_scale  # 2673mm
        assert isclose(result.scale_mm_per_pixel, expected_scale)
        assert isclose(result.height.mm, expected_height_mm)

    def test_quality_checks_reference_too_small(self):
        # Reference only 10px -> error
        ref_mark = create_reference_mark(
            Point(0, 0), Point(10, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 1000))

        result = self.estimator.estimate(ref_mark, body_mark)

        errors = [c for c in result.quality.checks if not c.passed and c.severity == "error"]
        assert any("reference_too_small" in c.name for c in errors)

    def test_quality_checks_body_too_small(self):
        ref_mark = create_reference_mark(
            Point(0, 0), Point(100, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 50))

        result = self.estimator.estimate(ref_mark, body_mark)

        errors = [c for c in result.quality.checks if not c.passed and c.severity == "error"]
        assert any("body_too_small" in c.name for c in errors)

    def test_quality_checks_identical_points(self):
        ref_mark = create_reference_mark(
            Point(0, 0), Point(0, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 1000))

        result = self.estimator.estimate(ref_mark, body_mark)

        errors = [c for c in result.quality.checks if not c.passed and c.severity == "error"]
        assert any("reference_points_identical" in c.name for c in errors)

    def test_quality_checks_implausible_ratio(self):
        # Body only 2x reference (too small for card at feet)
        ref_mark = create_reference_mark(
            Point(0, 0), Point(100, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 200))

        result = self.estimator.estimate(ref_mark, body_mark)

        warnings = [c for c in result.quality.checks if not c.passed and c.severity == "warning"]
        assert any("implausible_ratio_low" in c.name for c in warnings)

    def test_result_label(self):
        ref_mark = create_reference_mark(
            Point(0, 0), Point(100, 0),
            reference_key="iso_card",
            use_width=True,
        )
        body_mark = create_body_mark(Point(50, 0), Point(50, 1700))

        result = self.estimator.estimate(ref_mark, body_mark)

        assert result.label == "Reference-based estimate (not validated)"


class TestUnits:
    def test_height_conversions(self):
        h = Height.from_cm(180.0)
        assert h.mm == 1800.0
        assert isclose(h.to_inches(), 70.866, rel_tol=1e-3)
        feet, inches = h.to_feet_inches()
        assert feet == 5
        assert isclose(inches, 10.866, rel_tol=1e-3)

    def test_height_from_feet_inches(self):
        h = Height.from_feet_inches(5, 11)
        assert isclose(h.to_cm(), 180.34, rel_tol=1e-2)

    def test_format_metric(self):
        h = Height.from_cm(180.0)
        assert h.format(UnitSystem.METRIC) == "180.0 cm"
        h2 = Height.from_cm(180.0)
        assert h2.format(UnitSystem.METRIC, precision=0) == "180 cm"

    def test_format_imperial(self):
        h = Height.from_cm(180.0)
        formatted = h.format(UnitSystem.IMPERIAL, precision=1)
        assert "5'" in formatted and "10.9\"" in formatted

    def test_format_detailed(self):
        h = Height.from_cm(180.0)
        detailed = h.format_detailed(UnitSystem.METRIC)
        assert "180.0 cm" in detailed
        assert "5'" in detailed

    def test_parse_metric(self):
        assert parse_height_input("180", UnitSystem.METRIC).to_cm() == 180.0
        assert parse_height_input("180cm", UnitSystem.METRIC).to_cm() == 180.0
        assert parse_height_input("1.8m", UnitSystem.METRIC).to_cm() == 180.0

    def test_parse_imperial(self):
        h = parse_height_input("5'11\"", UnitSystem.IMPERIAL)
        assert isclose(h.to_cm(), 180.34, rel_tol=1e-2)
        h2 = parse_height_input("5 11", UnitSystem.IMPERIAL)
        assert isclose(h2.to_cm(), 180.34, rel_tol=1e-2)
        h3 = parse_height_input("71in", UnitSystem.IMPERIAL)
        assert isclose(h3.to_cm(), 180.34, rel_tol=1e-2)


class TestConfig:
    def test_reference_objects_exist(self):
        assert "iso_card" in REFERENCE_OBJECTS
        assert "a4_paper" in REFERENCE_OBJECTS
        assert "a4_landscape" in REFERENCE_OBJECTS

    def test_iso_card_dimensions(self):
        card = REFERENCE_OBJECTS["iso_card"]
        assert isclose(card.width_mm, 85.60)
        assert isclose(card.height_mm, 53.98)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])