"""Setup script to download and prepare the official CodeXGLUE Devign dataset.

Downloads the official Devign defect detection dataset splits (train, validation, test)
and saves them as:
  data/devign/train.jsonl
  data/devign/valid.jsonl
  data/devign/test.jsonl

Each line is a JSON object with:
  - 'id': int / identifier
  - 'func': source code string
  - 'target': 0 (clean / secure) or 1 (defect / vulnerable)
  - 'project': project origin (e.g. QEMU, FFmpeg)
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import DATA_DIR, TEST_FILE, TRAIN_FILE, VALID_FILE
from ai.defect.data.dataset import get_label_distribution, load_data, print_dataset_summary


def download_and_prepare_dataset(target_dir: Path, force: bool = False) -> None:
    """Download the official CodeXGLUE Devign dataset and write jsonl files."""
    target_dir.mkdir(parents=True, exist_ok=True)

    train_path = target_dir / "train.jsonl"
    valid_path = target_dir / "valid.jsonl"
    test_path = target_dir / "test.jsonl"

    files_exist = train_path.exists() and valid_path.exists() and test_path.exists()
    if files_exist and not force:
        print(f"[INFO] Dataset files already exist in {target_dir}:")
        print(f"  - {train_path.name} ({train_path.stat().st_size / 1024 / 1024:.2f} MB)")
        print(f"  - {valid_path.name} ({valid_path.stat().st_size / 1024 / 1024:.2f} MB)")
        print(f"  - {test_path.name} ({test_path.stat().st_size / 1024 / 1024:.2f} MB)")
        print("Use --force to re-download.")
        return

    print("============================================================")
    print("DOWNLOADING OFFICIAL CODEXGLUE DEVIGN DATASET")
    print("============================================================")
    print("Fetching 'google/code_x_glue_cc_defect_detection' from Hugging Face...")

    from datasets import load_dataset

    # Load official CodeXGLUE defect detection splits
    dataset_dict = load_dataset("google/code_x_glue_cc_defect_detection")

    split_mapping = {
        "train": train_path,
        "validation": valid_path,
        "test": test_path,
    }

    for hf_split, output_file in split_mapping.items():
        ds = dataset_dict[hf_split]
        print(f"Writing {len(ds)} records to {output_file.name}...")
        with open(output_file, "w", encoding="utf-8") as f:
            for item in ds:
                record = {
                    "id": item.get("id"),
                    "func": item.get("func"),
                    "target": int(item.get("target")),
                    "project": item.get("project", "unknown"),
                    "commit_id": item.get("commit_id", ""),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("[SUCCESS] All dataset splits saved successfully.\n")


def verify_dataset(target_dir: Path) -> None:
    """Load and verify each split, printing stats and previews."""
    print("============================================================")
    print("VERIFYING DATASET SPLITS")
    print("============================================================")

    for split in ["train", "valid", "test"]:
        records = load_data(split=split, data_dir=target_dir)
        print_dataset_summary(records, split_name=split)

    print("\n[SUCCESS] Dataset verification complete. All files valid.")


def main():
    parser = argparse.ArgumentParser(description="Download and verify CodeXGLUE Devign dataset.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_DIR),
        help="Directory to save the dataset JSONL files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files exist",
    )
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    download_and_prepare_dataset(data_path, force=args.force)
    verify_dataset(data_path)


if __name__ == "__main__":
    main()
