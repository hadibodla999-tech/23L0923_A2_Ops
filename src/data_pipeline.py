"""Data download, image audit, visual EDA, and stratified splitting for VisionGuard (23L0923)."""

import hashlib
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    EDA_DIR,
    KAGGLE_DATASET,
    MIN_IMAGE_SIDE,
    RANDOM_SEED,
    TEST_FRACTION,
    VAL_FRACTION,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def download_dataset() -> None:
    """Download and unzip the Kaggle dataset into data/raw if not already present."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in DATA_RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    if existing:
        print(f"[download] Found {len(existing)} existing images in {DATA_RAW_DIR}; skipping download.")
        return

    print(f"[download] Downloading {KAGGLE_DATASET} into {DATA_RAW_DIR}...")
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(DATA_RAW_DIR),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    print("[download] Download and extraction complete.")


def infer_label(path: Path) -> int | None:
    """Map folder name to binary label: 1 = AI-generated, 0 = real."""
    parts = [p.lower() for p in path.relative_to(DATA_RAW_DIR).parts[:-1]]
    joined = "/".join(parts)
    if any(tok in joined for tok in ("aiart", "ai", "fake", "generated")):
        return 1
    if "real" in joined:
        return 0
    return None


def file_md5(path: Path) -> str:
    """Compute MD5 hash of a file for duplicate detection."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_images() -> pd.DataFrame:
    """Audit all images in data/raw for readability, size, and duplicates."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    seen_hashes: dict[str, str] = {}

    all_files = sorted(p for p in DATA_RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print(f"[audit] Scanning {len(all_files)} candidate image files...")

    for path in all_files:
        label = infer_label(path)
        if label is None:
            continue
        rel_path = str(path.relative_to(DATA_RAW_DIR.parent)).replace("\\", "/")
        status = "ok"
        width, height = 0, 0
        md5 = ""

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                width, height = img.size
            if min(width, height) < MIN_IMAGE_SIDE:
                status = "too_small"
            else:
                md5 = file_md5(path)
                if md5 in seen_hashes:
                    status = "duplicate"
                else:
                    seen_hashes[md5] = rel_path
        except Exception:
            status = "corrupt"

        records.append(
            {
                "filepath": rel_path,
                "label": label,
                "class_name": "ai" if label == 1 else "real",
                "width": width,
                "height": height,
                "md5": md5,
                "status": status,
            }
        )

    df = pd.DataFrame(records)
    audit_path = DATA_PROCESSED_DIR / "audit_report.csv"
    df.to_csv(audit_path, index=False)
    print(f"[audit] Summary:\n{df['status'].value_counts().to_string()}")
    print(f"[audit] Saved audit report to {audit_path}")
    return df


def generate_eda_plots(clean_df: pd.DataFrame) -> None:
    """Generate class distribution bar chart and 4x2 sample grid."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution bar chart
    counts = clean_df["class_name"].value_counts().reindex(["real", "ai"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=["#334155", "#0ea5e9"], width=0.5)
    ax.set_title("VisionGuard (23L0923) — Clean Dataset Class Distribution", fontsize=12, fontweight="bold")
    ax.set_ylabel("Image Count")
    ax.set_xlabel("Class")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{int(h)}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    dist_path = EDA_DIR / "class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    print(f"[eda] Saved {dist_path}")

    # 2. Sample grid (4 real, 4 ai)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for row_idx, cls in enumerate(["real", "ai"]):
        sub = clean_df[clean_df["class_name"] == cls].sample(
            n=min(4, len(clean_df[clean_df["class_name"] == cls])),
            random_state=RANDOM_SEED,
        )
        for col_idx, (_, row) in enumerate(sub.iterrows()):
            ax = axes[row_idx, col_idx]
            img_path = DATA_RAW_DIR.parent / row["filepath"]
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_title(f"{cls.upper()} ({row['width']}x{row['height']})", fontsize=9)
            ax.axis("off")
    plt.suptitle("VisionGuard (23L0923) — Sample Images", fontsize=13, fontweight="bold")
    plt.tight_layout()
    grid_path = EDA_DIR / "sample_grid.png"
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    print(f"[eda] Saved {grid_path}")


def make_stratified_splits(clean_df: pd.DataFrame) -> None:
    """Create stratified 70/15/15 train/val/test splits."""
    train_df, temp_df = train_test_split(
        clean_df,
        test_size=VAL_FRACTION + TEST_FRACTION,
        stratify=clean_df["label"],
        random_state=RANDOM_SEED,
    )
    rel_test = TEST_FRACTION / (VAL_FRACTION + TEST_FRACTION)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out = DATA_PROCESSED_DIR / f"{name}.csv"
        split_df.to_csv(out, index=False)
        dist = split_df["class_name"].value_counts().to_dict()
        print(f"[split] {name}: {len(split_df)} rows -> {dist} ({out})")


def main() -> None:
    download_dataset()
    audit_df = audit_images()
    clean_df = audit_df[audit_df["status"] == "ok"].copy()
    if clean_df.empty:
        raise RuntimeError("No valid images found after audit!")
    generate_eda_plots(clean_df)
    make_stratified_splits(clean_df)


if __name__ == "__main__":
    main()
