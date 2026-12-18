"""Stage 1: APTOS 2019 dataset verification, duplicate clustering, and stratified split."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    ARTIFACTS_DIR,
    DATA_REPORT_PATH,
    RANDOM_SEED,
    REFER_MIN_DIAGNOSIS,
    SPLITS_CSV_PATH,
    SUPPORTED_IMAGE_EXTS,
    TEST_RATIO,
    TRAIN_CSV_PATH,
    TRAIN_IMAGES_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.preprocess import crop_black_borders, load_rgb_image


@dataclass
class ImageRecord:
    """Validated metadata and perceptual fingerprints for one dataset image row."""

    id_code: str
    diagnosis: int
    refer: int
    image_path: str
    sha256: str
    dhash_hex: str
    dhash_bits: np.ndarray
    gray_vec: np.ndarray


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash_bits(image: Image.Image, hash_size: int = 16) -> Tuple[np.ndarray, str]:
    """Compute a 256-bit (16x16) difference hash on border-cropped grayscale image."""
    cropped = crop_black_borders(image)
    gray = cropped.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.uint8)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten().astype(np.uint8)
    packed = np.packbits(bits)
    return bits, packed.tobytes().hex()


def compute_gray_signature(image: Image.Image, size: int = 32) -> np.ndarray:
    """Compute a zero-mean unit-norm 32x32 grayscale vector for structural verification."""
    cropped = crop_black_borders(image)
    gray = cropped.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    vec = np.asarray(gray, dtype=np.float32).flatten()
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    else:
        vec = np.zeros_like(vec)
    return vec


def _build_image_lookup(images_dir: Path) -> Dict[str, Path]:
    """Map image filename stem -> full path for fast lookup across extensions."""
    lookup: Dict[str, Path] = {}
    for entry in images_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            lookup[entry.stem] = entry
    return lookup


def _verify_and_fingerprint_image(path: Path) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """Verify image readability and return (sha256, dhash_hex, dhash_bits, gray_vec)."""
    with Image.open(path) as img:
        img.verify()
    rgb = load_rgb_image(path)
    bits, hex_str = compute_dhash_bits(rgb, hash_size=16)
    gray_vec = compute_gray_signature(rgb, size=32)
    return compute_sha256(path), hex_str, bits, gray_vec


def _cluster_duplicates(
    records: Sequence[ImageRecord],
    max_hamming: int = 12,
    min_cosine: float = 0.990,
) -> List[int]:
    """Cluster exact (SHA-256) and verified near-duplicate images via Union-Find.

    Requiring both high 32x32 structural correlation and low 256-bit dHash distance
    prevents distinct circular fundus photos from chaining into mega-clusters.
    """
    n = len(records)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_sha: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        if rec.sha256 in by_sha:
            union(idx, by_sha[rec.sha256])
        else:
            by_sha[rec.sha256] = idx

    if n > 1:
        vecs = np.stack([rec.gray_vec for rec in records], axis=0)
        bits = np.stack([rec.dhash_bits for rec in records], axis=0)
        sim_matrix = vecs @ vecs.T
        rows, cols = np.where(np.triu(sim_matrix >= min_cosine, k=1))
        for i, j in zip(rows.tolist(), cols.tolist()):
            hamming = int(np.count_nonzero(bits[i] != bits[j]))
            if hamming <= max_hamming:
                union(i, j)

    root_to_gid: Dict[int, int] = {}
    group_ids: List[int] = []
    for idx in range(n):
        root = find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        group_ids.append(root_to_gid[root])
    return group_ids


def _resolve_duplicate_conflicts(
    df: pd.DataFrame,
    conflict_policy: str = "drop",
) -> Tuple[pd.DataFrame, List[dict]]:
    """Inspect duplicate clusters, resolve binary label conflicts, and return clean DataFrame."""
    if conflict_policy not in {"drop", "keep_max"}:
        raise ValueError(f"Unsupported conflict_policy: {conflict_policy}")

    duplicate_clusters: List[dict] = []
    drop_groups = set()
    group_refer_override: Dict[int, int] = {}
    group_diag_override: Dict[int, int] = {}

    for gid, grp in df.groupby("group_id", sort=True):
        if len(grp) <= 1:
            continue
        unique_diags = sorted(int(x) for x in grp["diagnosis"].unique())
        unique_refers = sorted(int(x) for x in grp["refer"].unique())
        has_binary_conflict = len(unique_refers) > 1
        has_grade_conflict = len(unique_diags) > 1

        action = "kept_same_split"
        if has_binary_conflict:
            if conflict_policy == "drop":
                drop_groups.add(int(gid))
                action = "dropped_binary_conflict"
            else:
                max_diag = max(unique_diags)
                group_diag_override[int(gid)] = max_diag
                group_refer_override[int(gid)] = 1 if max_diag >= REFER_MIN_DIAGNOSIS else 0
                action = "kept_highest_severity"

        duplicate_clusters.append(
            {
                "group_id": int(gid),
                "size": int(len(grp)),
                "id_codes": grp["id_code"].tolist(),
                "diagnoses": [int(x) for x in grp["diagnosis"].tolist()],
                "binary_conflict": bool(has_binary_conflict),
                "grade_conflict": bool(has_grade_conflict),
                "action": action,
            }
        )

    clean = df[~df["group_id"].isin(drop_groups)].copy()
    if group_refer_override:
        for gid, refer_val in group_refer_override.items():
            mask = clean["group_id"] == gid
            clean.loc[mask, "refer"] = refer_val
            clean.loc[mask, "diagnosis"] = group_diag_override[gid]

    return clean.reset_index(drop=True), duplicate_clusters


def _stratified_group_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Split DataFrame ~70/15/15 stratified by binary refer label at duplicate-group level."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    group_df = (
        df.groupby("group_id", sort=True)
        .agg(refer=("refer", "max"))
        .reset_index()
    )
    if len(group_df) < 3 or group_df["refer"].nunique() < 2:
        raise ValueError("Need at least 3 groups and both classes to perform stratified split.")

    val_test_ratio = val_ratio + test_ratio
    sss_train = StratifiedShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss_train.split(group_df["group_id"], group_df["refer"]))

    train_groups = set(group_df.iloc[train_idx]["group_id"].tolist())
    temp_df = group_df.iloc[temp_idx].reset_index(drop=True)

    test_share_of_temp = test_ratio / val_test_ratio
    sss_val_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_share_of_temp, random_state=seed
    )
    val_idx, test_idx = next(sss_val_test.split(temp_df["group_id"], temp_df["refer"]))

    val_groups = set(temp_df.iloc[val_idx]["group_id"].tolist())
    test_groups = set(temp_df.iloc[test_idx]["group_id"].tolist())

    def assign_split(gid: int) -> str:
        if gid in train_groups:
            return "train"
        if gid in val_groups:
            return "val"
        if gid in test_groups:
            return "test"
        raise RuntimeError(f"Unassigned group_id {gid}")

    out = df.copy()
    out["split"] = out["group_id"].map(assign_split)
    return out


def run_data_check(
    csv_path: Path = TRAIN_CSV_PATH,
    images_dir: Path = TRAIN_IMAGES_DIR,
    report_path: Path = DATA_REPORT_PATH,
    splits_path: Path = SPLITS_CSV_PATH,
    conflict_policy: str = "drop",
    max_hamming: int = 12,
    min_cosine: float = 0.990,
    seed: int = RANDOM_SEED,
) -> dict:
    """Validate APTOS 2019 files, build data quality report, and write stratified splits."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing labels CSV at '{csv_path}'. Place APTOS 2019 train.csv in data/ before running."
        )
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(
            f"Missing images directory at '{images_dir}'. Place APTOS 2019 train_images/ in data/ before running."
        )

    raw_df = pd.read_csv(csv_path)
    required_cols = {"id_code", "diagnosis"}
    if not required_cols.issubset(raw_df.columns):
        raise ValueError(f"CSV must contain columns {sorted(required_cols)}; got {list(raw_df.columns)}")

    raw_df["id_code"] = raw_df["id_code"].astype(str).str.strip()
    raw_class_counts = {str(k): int(v) for k, v in raw_df["diagnosis"].value_counts().sort_index().items()}

    lookup = _build_image_lookup(images_dir)
    records: List[ImageRecord] = []
    missing_files: List[str] = []
    corrupt_files: List[dict] = []
    invalid_labels: List[dict] = []

    for row in raw_df.itertuples(index=False):
        id_code = str(row.id_code)
        try:
            diagnosis = int(row.diagnosis)
        except (TypeError, ValueError):
            invalid_labels.append({"id_code": id_code, "diagnosis": str(row.diagnosis)})
            continue

        if diagnosis not in {0, 1, 2, 3, 4}:
            invalid_labels.append({"id_code": id_code, "diagnosis": diagnosis})
            continue

        img_path = lookup.get(id_code)
        if img_path is None:
            missing_files.append(id_code)
            continue

        try:
            sha256, dhash_hex, dhash_bits, gray_vec = _verify_and_fingerprint_image(img_path)
        except Exception as exc:  # noqa: BLE001 - report corrupt image details cleanly
            corrupt_files.append({"id_code": id_code, "path": str(img_path), "error": str(exc)})
            continue

        records.append(
            ImageRecord(
                id_code=id_code,
                diagnosis=diagnosis,
                refer=1 if diagnosis >= REFER_MIN_DIAGNOSIS else 0,
                image_path=str(img_path),
                sha256=sha256,
                dhash_hex=dhash_hex,
                dhash_bits=dhash_bits,
                gray_vec=gray_vec,
            )
        )

    if not records:
        raise RuntimeError("No valid readable images were found to build splits.")

    valid_df = pd.DataFrame(
        [
            {
                "id_code": r.id_code,
                "diagnosis": r.diagnosis,
                "refer": r.refer,
                "image_path": r.image_path,
                "sha256": r.sha256,
                "dhash": r.dhash_hex,
            }
            for r in records
        ]
    )
    valid_df["group_id"] = _cluster_duplicates(
        records, max_hamming=max_hamming, min_cosine=min_cosine
    )

    clean_df, duplicate_clusters = _resolve_duplicate_conflicts(
        valid_df, conflict_policy=conflict_policy
    )
    split_df = _stratified_group_split(clean_df, seed=seed)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    split_summary = {}
    for split_name in ("train", "val", "test"):
        sub = split_df[split_df["split"] == split_name]
        split_summary[split_name] = {
            "images": int(len(sub)),
            "groups": int(sub["group_id"].nunique()),
            "no_referral_0_1": int((sub["refer"] == 0).sum()),
            "refer_2_4": int((sub["refer"] == 1).sum()),
            "refer_rate": round(float(sub["refer"].mean()), 4) if len(sub) else 0.0,
        }

    report = {
        "total_csv_rows": int(len(raw_df)),
        "valid_readable_images": int(len(valid_df)),
        "clean_images_after_conflict_handling": int(len(split_df)),
        "raw_diagnosis_counts": raw_class_counts,
        "binary_counts_valid": {
            "no_referral_0_1": int((valid_df["refer"] == 0).sum()),
            "refer_2_4": int((valid_df["refer"] == 1).sum()),
        },
        "missing_image_count": len(missing_files),
        "missing_image_ids": missing_files,
        "corrupt_file_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "invalid_label_count": len(invalid_labels),
        "invalid_labels": invalid_labels,
        "duplicate_cluster_count": len(duplicate_clusters),
        "binary_conflict_cluster_count": sum(1 for c in duplicate_clusters if c["binary_conflict"]),
        "conflict_policy": conflict_policy,
        "duplicate_clusters": duplicate_clusters,
        "splits": split_summary,
    }

    split_df.to_csv(splits_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate APTOS 2019 data and build stratified splits.")
    parser.add_argument("--csv", type=Path, default=TRAIN_CSV_PATH, help="Path to train.csv")
    parser.add_argument("--images-dir", type=Path, default=TRAIN_IMAGES_DIR, help="Path to train_images/")
    parser.add_argument(
        "--conflict-policy",
        choices=("drop", "keep_max"),
        default="drop",
        help="How to handle duplicate clusters with conflicting binary refer/no-refer labels.",
    )
    args = parser.parse_args()

    report = run_data_check(
        csv_path=args.csv,
        images_dir=args.images_dir,
        conflict_policy=args.conflict_policy,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "duplicate_clusters"}, indent=2))


if __name__ == "__main__":
    main()
