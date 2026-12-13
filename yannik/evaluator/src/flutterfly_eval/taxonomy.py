"""Rule-based behaviour classes (behavior_atlas_spec.md section 6.1).

Every class has a confidence in [0, 1] that ramps linearly between two thresholds, so a query can
ask for confident examples only. A structure has every class whose confidence reaches `PRESENT`;
reliability counts only `CONFIDENT` ones. Thresholds are first guesses to be tuned against a
labelled set; change them here, bump `TAXONOMY_VERSION` and run `flutterfly-eval atlas
reclassify`, which re-labels stored descriptors without simulating anything.

Units: `body_speed` in body lengths, `turn_rate` and `spin` in rad, all per 100 ticks; `growth`
in log mass per 1000 ticks.
"""

from __future__ import annotations

from collections.abc import Mapping

from .behavior import Behavior

TAXONOMY_VERSION = 1
#: A class is assigned at this confidence.
PRESENT = 0.5
#: Only classes this confident count toward a recipe's reliability.
CONFIDENT = 0.6

#: Class name -> one-line meaning, for help texts and the dashboard.
CLASSES: Mapping[str, str] = {
    "blob": "stays put, does not spin, pulse or grow",
    "glider": "travels in a straight line",
    "wanderer": "travels without a steady direction",
    "circler": "travels along a curve, turning one way",
    "rotor": "spins in place",
    "pulsar": "grows and shrinks periodically",
    "vesicle": "hollow: a ring or membrane around a sparse inside",
    "filament": "long and thin",
    "grower": "keeps gaining mass",
    "replicator": "splits into copies of itself",
    "differentiated": "at least two tissue types",
    "bilateral": "mirror-symmetric outline without rotational symmetry",
    "radial": "rotationally symmetric outline (3- to 8-fold)",
    "butterfly": "high calibrated butterfly score",
    "chimera": "built by several genomes together",
}


def ramp(x: float | None, start: float, full: float) -> float:
    """0 at `start`, 1 at `full`, linear in between (either direction)."""
    if x is None:
        return 0.0
    t = (x - start) / (full - start)
    return float(min(1.0, max(0.0, t)))


def classify(b: Behavior, butterfly_score: float | None = None) -> dict[str, float]:
    """Confidence of every class, including those below `PRESENT`."""
    moving = ramp(b.body_speed, 0.08, 0.25)
    turning = ramp(abs(b.turn_rate), 0.15, 0.4)
    straight = ramp(b.straightness, 0.5, 0.8)
    rotor = (1.0 - moving) * ramp(abs(b.spin), 0.15, 0.4)
    pulsar = ramp(b.pulse_power, 0.3, 0.6)
    grower = ramp(b.growth, 0.15, 0.4)
    circler = moving * turning
    conf = {
        "glider": moving * straight * (1.0 - turning),
        "wanderer": moving * (1.0 - ramp(b.straightness, 0.3, 0.5)) * (1.0 - turning),
        "circler": circler,
        "rotor": rotor,
        "pulsar": pulsar,
        "vesicle": ramp(b.hollowness, 0.35, 0.6),
        "filament": ramp(b.elongation, 0.75, 0.9),
        "grower": grower,
        "replicator": ramp(b.fission_rate, 0.0, 0.5),
        "blob": (1.0 - moving) * (1.0 - rotor) * (1.0 - pulsar) * (1.0 - grower),
        "differentiated": ramp(b.tissue_types, 1, 2),
        "bilateral": ramp(b.bilateral_sym, 0.5, 0.75) * (1.0 - ramp(b.radial_sym, 0.6, 0.85)),
        "radial": ramp(b.radial_sym, 0.6, 0.85),
        "butterfly": ramp(butterfly_score, 0.4, 0.75),
        "chimera": ramp(1.0 - b.genome_purity, 0.1, 0.3),
    }
    return {name: round(conf[name], 4) for name in CLASSES}


def labels(b: Behavior, butterfly_score: float | None = None) -> dict[str, float]:
    """Assigned classes with their confidence, most confident first."""
    present = {k: v for k, v in classify(b, butterfly_score).items() if v >= PRESENT}
    return dict(sorted(present.items(), key=lambda kv: -kv[1]))


def describe(classes: Mapping[str, float]) -> str:
    """`bilateral differentiated glider`: modifiers first, then the main class."""
    modifiers = ("butterfly", "bilateral", "radial", "differentiated", "chimera")
    names = [c for c in modifiers if c in classes] + [c for c in classes if c not in modifiers]
    return " ".join(names) or "unclassified"
