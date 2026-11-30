import json
from pathlib import Path

ARCHIVE_DIR = Path(r"C:\Users\Asus\Downloads\archive")
OUTPUT_FILE = Path(__file__).resolve().parent / "dataset_manifest.json"


def find_pairs(data_dir: Path):
    image_dir = data_dir / "train"
    pairs = []
    for image_path in sorted(image_dir.glob("*_sat.jpg")):
        mask_path = image_path.with_name(image_path.name.replace("_sat.jpg", "_mask.png"))
        if mask_path.exists():
            pairs.append({
                "image": str(image_path),
                "mask": str(mask_path),
            })
    return pairs


def main():
    if not ARCHIVE_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {ARCHIVE_DIR}")

    train_pairs = find_pairs(ARCHIVE_DIR)
    if not train_pairs:
        raise ValueError(f"No paired training samples found in {ARCHIVE_DIR / 'train'}.")

    val_count = max(1, int(len(train_pairs) * 0.15))
    val_pairs = train_pairs[:val_count]
    train_pairs = train_pairs[val_count:]

    manifest = {
        "dataset_root": str(ARCHIVE_DIR),
        "image_size": [128, 128],
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "train": train_pairs,
        "val": val_pairs,
    }
    OUTPUT_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created dataset manifest with {len(train_pairs)} train and {len(val_pairs)} validation samples at {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
