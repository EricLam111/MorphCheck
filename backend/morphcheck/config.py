"""Domain configuration, material constants, slider bounds, and presets for MorphCheck."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List


# Consistent SI (mm - N - MPa) engineering unit system: 1 MPa = 1 N/mm^2
MATERIAL_NAME: str = "6061-T6 Aluminum"
YOUNGS_MODULUS_MPA: float = 68_900.0
POISSON_RATIO: float = 0.33
YIELD_STRENGTH_MPA: float = 276.0

# Fixed nominal bracket dimensions (mm)
BRACKET_WIDTH_MM: float = 40.0
VERTICAL_LEG_HEIGHT_MM: float = 80.0


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    unit: str
    ui_min: float
    ui_max: float
    id_min: float
    id_max: float
    default: float
    step: float


SLIDER_SPECS: List[SliderSpec] = [
    SliderSpec(
        key="wall_thickness",
        label="Wall thickness",
        unit="mm",
        ui_min=3.5,
        ui_max=22.0,
        id_min=8.0,
        id_max=18.0,
        default=12.0,
        step=0.1,
    ),
    SliderSpec(
        key="fillet_radius",
        label="Inner fillet radius",
        unit="mm",
        ui_min=1.0,
        ui_max=14.0,
        id_min=4.0,
        id_max=12.0,
        default=7.0,
        step=0.1,
    ),
    SliderSpec(
        key="flange_length",
        label="Flange length",
        unit="mm",
        ui_min=50.0,
        ui_max=135.0,
        id_min=60.0,
        id_max=105.0,
        default=80.0,
        step=0.5,
    ),
    SliderSpec(
        key="hole_radius",
        label="Mounting hole radius",
        unit="mm",
        ui_min=3.0,
        ui_max=11.5,
        id_min=4.0,
        id_max=8.0,
        default=5.5,
        step=0.1,
    ),
    SliderSpec(
        key="tip_load",
        label="Tip load",
        unit="N",
        ui_min=400.0,
        ui_max=4200.0,
        id_min=600.0,
        id_max=2400.0,
        default=1400.0,
        step=10.0,
    ),
]

SLIDER_BY_KEY: Dict[str, SliderSpec] = {s.key: s for s in SLIDER_SPECS}


@dataclass(frozen=True)
class BracketParams:
    wall_thickness: float = 12.0
    fillet_radius: float = 7.0
    flange_length: float = 80.0
    hole_radius: float = 5.5
    tip_load: float = 1400.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def is_in_distribution(self) -> bool:
        for spec in SLIDER_SPECS:
            val = getattr(self, spec.key)
            if val < spec.id_min or val > spec.id_max:
                return False
        return True

    def out_of_distribution_keys(self) -> List[str]:
        keys: List[str] = []
        for spec in SLIDER_SPECS:
            val = getattr(self, spec.key)
            if val < spec.id_min or val > spec.id_max:
                keys.append(spec.key)
        return keys


PRESETS: Dict[str, Dict[str, object]] = {
    "nominal_safe": {
        "id": "nominal_safe",
        "label": "Nominal safe",
        "description": "In-distribution bracket comfortably below yield strength.",
        "params": BracketParams(
            wall_thickness=12.5,
            fillet_radius=7.5,
            flange_length=80.0,
            hole_radius=5.5,
            tip_load=1350.0,
        ).to_dict(),
    },
    "near_yield_borderline": {
        "id": "near_yield_borderline",
        "label": "Near-yield borderline",
        "description": "High-load in-distribution design near yield threshold.",
        "params": BracketParams(
            wall_thickness=8.4,
            fillet_radius=4.5,
            flange_length=102.0,
            hole_radius=7.5,
            tip_load=2250.0,
        ).to_dict(),
    },
    "ood_thin_wall": {
        "id": "ood_thin_wall",
        "label": "Thin-wall extrapolation",
        "description": "Out-of-distribution thin wall and sharp fillet triggering solver escalation.",
        "params": BracketParams(
            wall_thickness=4.4,
            fillet_radius=1.8,
            flange_length=122.0,
            hole_radius=9.8,
            tip_load=2600.0,
        ).to_dict(),
    },
}
