"""Run every release check and the unit suite, stopping on the first failure."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import subprocess

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ("verify_port_impedance", "verify_passivity_and_cone", "verify_checkpoints",
          "verify_safety", "verify_training_protocol", "reproduce_statistics", "demo_controller")


def run(args):
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)
    print("PASS (exit 0)", flush=True)


if __name__ == "__main__":
    for name in CHECKS:
        run(["scripts/" + name + ".py"])
    run(["-m", "unittest", "discover", "-s", "tests", "-v"])
    print("All seven checks and unit tests passed.")
