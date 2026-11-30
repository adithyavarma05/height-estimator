"""
Unit conversion utilities for height measurements.
"""

from dataclasses import dataclass
from enum import Enum


class UnitSystem(str, Enum):
    METRIC = "metric"
    IMPERIAL = "imperial"


@dataclass(frozen=True)
class Height:
    """Height measurement in millimeters (internal representation)."""
    mm: float

    @classmethod
    def from_cm(cls, cm: float) -> "Height":
        return cls(mm=cm * 10.0)

    @classmethod
    def from_m(cls, m: float) -> "Height":
        return cls(mm=m * 1000.0)

    @classmethod
    def from_inches(cls, inches: float) -> "Height":
        return cls(mm=inches * 25.4)

    @classmethod
    def from_feet_inches(cls, feet: int, inches: float) -> "Height":
        total_inches = feet * 12 + inches
        return cls.from_inches(total_inches)

    @classmethod
    def parse(cls, value: str, system: UnitSystem) -> "Height | None":
        """Parse a height string input in the given unit system."""
        value = value.strip()
        if not value:
            return None

        try:
            if system == UnitSystem.METRIC:
                # Accept "180cm", "1.8m", "180", "1.80"
                if value.endswith("cm"):
                    return cls.from_cm(float(value[:-2]))
                if value.endswith("m"):
                    return cls.from_m(float(value[:-1]))
                # Assume cm if no unit
                return cls.from_cm(float(value))
            else:
                # Accept "5'11\"", "5'11", "5 11", "71in", "71"
                value = value.replace('"', '').replace("″", "")
                if "'" in value or "′" in value:
                    parts = value.replace("′", "'").split("'")
                    feet = int(parts[0])
                    inches = float(parts[1]) if len(parts) > 1 and parts[1] else 0
                    return cls.from_feet_inches(feet, inches)
                # Handle space-separated "5 11" format
                parts = value.split()
                if len(parts) == 2:
                    try:
                        feet = int(parts[0])
                        inches = float(parts[1])
                        return cls.from_feet_inches(feet, inches)
                    except ValueError:
                        pass
                if value.endswith("in"):
                    return cls.from_inches(float(value[:-2]))
                # Assume inches if no unit
                return cls.from_inches(float(value))
        except (ValueError, IndexError):
            return None

    def to_cm(self) -> float:
        return self.mm / 10.0

    def to_m(self) -> float:
        return self.mm / 1000.0

    def to_inches(self) -> float:
        return self.mm / 25.4

    def to_feet_inches(self) -> tuple[int, float]:
        total_inches = self.to_inches()
        feet = int(total_inches // 12)
        inches = total_inches % 12
        return feet, inches

    def format(self, system: UnitSystem, precision: int = 1) -> str:
        """Format height for display in the given unit system."""
        if system == UnitSystem.METRIC:
            cm = self.to_cm()
            # Always show cm for human heights (under 3m)
            return f"{cm:.{precision}f} cm"
        else:
            feet, inches = self.to_feet_inches()
            return f"{feet}' {inches:.{precision}f}\""

    def format_detailed(self, system: UnitSystem, precision: int = 1) -> str:
        """Format height with both unit systems shown."""
        primary = self.format(system, precision)
        secondary_system = UnitSystem.IMPERIAL if system == UnitSystem.METRIC else UnitSystem.METRIC
        secondary = self.format(secondary_system, precision)
        return f"{primary} ({secondary})"


def parse_height_input(value: str, system: UnitSystem) -> Height | None:
    """Parse a height string input in the given unit system (module-level function)."""
    return Height.parse(value, system)