"""
install_deps.py
---------------
Robust dependency installer with per-package retries.
Run this once before anything else.

Usage:
  py -3.11 install_deps.py
"""

import subprocess
import sys
import time

PYTHON = sys.executable

PACKAGES = [
    # Name             pip install string               Large?
    ("scipy",          "scipy",                         True),
    ("matplotlib",     "matplotlib",                    True),
    ("pandas",         "pandas",                        True),
    ("polars",         "polars",                        True),
    ("ultralytics",    "ultralytics",                   True),
    ("grad-cam",       "grad-cam",                      False),
    ("tensorboard",    "tensorboard",                   True),
    ("seaborn",        "seaborn",                       False),
]

def is_installed(name: str) -> bool:
    try:
        result = subprocess.run(
            [PYTHON, "-m", "pip", "show", name],
            capture_output=True, text=True
        )
        return result.returncode == 0
    except Exception:
        return False

def install(pkg: str, large: bool, retries: int = 5) -> bool:
    timeout = 300 if large else 60
    for attempt in range(1, retries + 1):
        print(f"  Installing {pkg} (attempt {attempt}/{retries})...")
        result = subprocess.run(
            [PYTHON, "-m", "pip", "install", pkg,
             "--timeout", str(timeout), "--retries", "3"],
            capture_output=False
        )
        if result.returncode == 0:
            print(f"  ✓ {pkg} installed successfully.")
            return True
        wait = 5 * attempt
        print(f"  ✗ Failed. Waiting {wait}s before retry...")
        time.sleep(wait)
    print(f"  ✗✗ FAILED to install {pkg} after {retries} attempts.")
    return False

def main():
    print("="*55)
    print("  Hybrid DINO-YOLOv8 Dependency Installer")
    print("="*55)
    failed = []
    for display_name, pip_name, large in PACKAGES:
        check_name = pip_name.split("[")[0].split(">=")[0].split("==")[0]
        if is_installed(check_name):
            print(f"  ✓ Already installed: {display_name}")
            continue
        ok = install(pip_name, large)
        if not ok:
            failed.append(display_name)
    print()
    if failed:
        print(f"⚠  The following packages FAILED: {', '.join(failed)}")
        print("   Try running manually with a stable connection:")
        for name in failed:
            print(f"     py -3.11 -m pip install {name}")
    else:
        print("✅  All dependencies installed successfully!")
    print()

if __name__ == "__main__":
    main()
