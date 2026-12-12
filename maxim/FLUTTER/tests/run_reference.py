"""Run fast portable reference checks. Native Rust tests are a separate step."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
NAMES=("arithmetic_checks.py","field_force_checks.py","ecology_checks.py","discovery_checks.py","morphology_study_checks.py","continuous_field_checks.py","release10_checks.py","release11_checks.py","release12_checks.py","checkpoint_checks.py","release14_checks.py","release16_checks.py")
for name in NAMES:
    subprocess.run([sys.executable,str(ROOT/"tests"/name)],cwd=ROOT,check=True)
print("All portable reference checks passed.")
