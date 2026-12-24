"""Analytical mooring branches only. The CLI example uses generic values,
not the authors' identified WEC. Supply --plant-config for other systems.
"""
from dataclasses import dataclass


class PiecewiseMooring:
    """Equations (2)-(3), positive span measured downward from the fairlead."""

    n_lines: int
    k_Npm: float
    weight_Npm: float
    length_m: float
    reference_distance_m: float
    seabed_touchdown_branch: bool = False

    def _transition_distance_m(self) -> float:
        return self.length_m * (1.0 + self.weight_Npm / (2.0 * self.k_Npm))

    def _taut_stiffness_Npm(self) -> float:
        return self.n_lines * self.k_Npm

    def _slack_stiffness_Npm(self) -> float:
        denom = 1.0 + self.weight_Npm / (2.0 * self.k_Npm)
        if self.seabed_touchdown_branch:
            return self.n_lines * self.weight_Npm / denom
        return 0.5 * self.n_lines * self.weight_Npm / denom

    transition_distance_m = property(_transition_distance_m)
    taut_stiffness_Npm = property(_taut_stiffness_Npm)
    slack_stiffness_Npm = property(_slack_stiffness_Npm)

    def vertical_force_N(self, span_m: float) -> float:
        """Total upward positive vertical mooring restoring force (downward pull < 0)."""
        d, w, k, L0 = float(span_m), self.weight_Npm, self.k_Npm, self.length_m
        taut = k * (d - L0) + 0.5 * w * L0
        denom = 1.0 + w / (2.0 * k)
        if self.seabed_touchdown_branch:
            slack = w * (d / denom)
        else:
            slack = 0.5 * w * (L0 + d / denom)
        return -self.n_lines * max(taut, slack)


PiecewiseMooring = dataclass(frozen=True)(PiecewiseMooring)


def from_plant(plant, seabed=False):
    m = plant["mooring"]
    return PiecewiseMooring(m["n_lines"], m["k_per_line"], m["weight_per_line"],
                            m["L0"], m["D0"], seabed)
