"""Equations (7)-(8). Default values are generic illustrations, not the authors' WEC."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import argparse
import cmath
import math

from src.config import config, load_plant
from src.mooring.models import from_plant


def impedance(plant, omega, stiffness):
    h = plant["hydrodynamics"]
    zo = h["D_oo"] + 1j * (omega * (h["m_outer"] + h["A_oo"]) - h["K_hs_outer"] / omega)
    zi = h["D_ii"] + 1j * (omega * (h["m_inner"] + h["A_ii"])
                         - (h["K_hs_inner"] + stiffness) / omega)
    mutual = h["D_oi"] + 1j * omega * h["A_oi"]
    return (zo * zi - mutual**2) / (zo + zi + 2 * mutual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant-config")
    plant = load_plant(parser.parse_args().plant_config)
    omega = 2 * math.pi / config("controller")["T_p_nom_s"]
    vertical = from_plant(plant)
    bed = from_plant(plant, seabed=True)
    taut = impedance(plant, omega, vertical.taut_stiffness_Npm)
    assert taut.real > 0
    for model, label in [(vertical, "Vertical limit"), (bed, "Seabed supported")]:
        slack = impedance(plant, omega, model.slack_stiffness_Npm)
        rotation = math.degrees(cmath.phase(slack / taut))
        ratio = slack.real / taut.real
        assert rotation > 0 and ratio > 1, (label, rotation, ratio)
        if plant == load_plant():
            assert rotation > 75 and ratio > 7
        print(f"{label}: Re(Z) {taut.real:.4f} -> {slack.real:.4f} N s/m,"
              f" rotation {rotation:.4f} deg, ratio {ratio:.4f}")


if __name__ == "__main__":
    main()
