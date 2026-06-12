"""
download_gtsdb.py
------------------
Auto-downloads the GTSDB (German Traffic Sign Detection Benchmark) dataset
from the public ERDA archive and runs the YOLO-format preprocessing pipeline.

Usage:
    python download_gtsdb.py
"""

import os
import sys
import zipfile
import urllib.request
import shutil
from pathlib import Path
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────

GTSDB_URL     = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
ZIP_NAME      = "FullIJCNN2013.zip"
RAW_DIR       = Path("./data/gtsdb_raw")
OUTPUT_DIR    = Path("./data/gtsdb_yolo")
ZIP_PATH      = Path("./data") / ZIP_NAME

# ── Download helper ──────────────────────────────────────────────────────────

class _TqdmHook(tqdm):
    """Progress bar hook for urllib."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url}")
    print(f"        → {dest}")
    with _TqdmHook(unit="B", unit_scale=True, unit_divisor=1024,
                   miniters=1, desc=dest.name) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    print(f"[OK] Download complete ({dest.stat().st_size / 1e6:.1f} MB)")


# ── Extract ──────────────────────────────────────────────────────────────────

def extract_zip(zip_path: Path, target_dir: Path) -> None:
    print(f"\n[EXTRACT] {zip_path.name} → {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting"):
            zf.extract(member, target_dir)
    print(f"[OK] Extracted {len(members)} files.")


def locate_gt_txt(root: Path) -> Path:
    """Recursively finds gt.txt; GTSDB zip may have a sub-folder."""
    hits = list(root.rglob("gt.txt"))
    if not hits:
        raise FileNotFoundError(f"gt.txt not found under {root}")
    return hits[0].parent   # return the directory that contains gt.txt


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  GTSDB Auto-Downloader + YOLO Preprocessor")
    print("=" * 60)

    # ── Step 1: Download ────────────────────────────────────────────────────
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 10_000_000:
        print(f"\n[SKIP] Zip already present: {ZIP_PATH}")
    else:
        print("\n[STEP 1] Downloading dataset...")
        download_file(GTSDB_URL, ZIP_PATH)

    # ── Step 2: Extract ─────────────────────────────────────────────────────
    if RAW_DIR.exists() and any(RAW_DIR.rglob("gt.txt")):
        print(f"\n[SKIP] Raw data already extracted: {RAW_DIR}")
    else:
        print("\n[STEP 2] Extracting dataset...")
        extract_zip(ZIP_PATH, RAW_DIR)

        # If zip extracted into a sub-folder, flatten it
        actual_gt_dir = locate_gt_txt(RAW_DIR)
        if actual_gt_dir != RAW_DIR:
            print(f"[INFO] Moving files from {actual_gt_dir} → {RAW_DIR}")
            for f in actual_gt_dir.iterdir():
                shutil.move(str(f), RAW_DIR / f.name)
            # Clean up now-empty subdir
            try:
                actual_gt_dir.rmdir()
            except Exception:
                pass

    ppm_count = len(list(RAW_DIR.glob("*.ppm")))
    print(f"\n[INFO] Raw directory contains {ppm_count} .ppm files + gt.txt")

    # ── Step 3: Preprocess ──────────────────────────────────────────────────
    if (OUTPUT_DIR / "dataset.yaml").exists():
        print(f"\n[SKIP] YOLO dataset already prepared: {OUTPUT_DIR}")
    else:
        print("\n[STEP 3] Running GTSDB → YOLO preprocessing pipeline...")
        sys.path.insert(0, str(Path(__file__).parent))
        from src.data.gtsdb_preprocessing import process_dataset
        process_dataset(
            raw_dir    = RAW_DIR,
            output_dir = OUTPUT_DIR,
            img_size   = 640,
            train_ratio= 0.70,
            val_ratio  = 0.20,
            seed       = 42,
        )

    print("\n" + "=" * 60)
    print("  Dataset ready!")
    print(f"  YOLO data → {OUTPUT_DIR.resolve()}")
    print(f"  Config    → {(OUTPUT_DIR / 'dataset.yaml').resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
