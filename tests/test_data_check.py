"""Unit tests for Stage 1 data check, duplicate clustering, and stratified splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data_check import run_data_check


def _save_unique_image(path: Path, seed: int, fmt: str = "PNG") -> None:
    """Write a deterministic unique textured RGB image to disk."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format=fmt)


def test_missing_data_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_data_check(
            csv_path=tmp_path / "train.csv",
            images_dir=tmp_path / "train_images",
            report_path=tmp_path / "report.json",
            splits_path=tmp_path / "splits.csv",
        )


def test_data_check_reports_corrupt_missing_and_groups_duplicates(tmp_path: Path) -> None:
    images_dir = tmp_path / "train_images"
    images_dir.mkdir()
    rows = []

    # 10 no-referral (grades 0-1) + 10 refer (grades 2-4) unique images.
    for i in range(10):
        code = f"noref_{i}"
        _save_unique_image(images_dir / f"{code}.png", seed=100 + i)
        rows.append({"id_code": code, "diagnosis": i % 2})

    for i in range(10):
        code = f"ref_{i}"
        _save_unique_image(images_dir / f"{code}.png", seed=200 + i)
        rows.append({"id_code": code, "diagnosis": 2 + (i % 3)})

    # Consistent duplicate of ref_0 (exact copy).
    dup_bytes = (images_dir / "ref_0.png").read_bytes()
    (images_dir / "ref_0_dup.png").write_bytes(dup_bytes)
    rows.append({"id_code": "ref_0_dup", "diagnosis": 3})

    # Conflicting binary duplicate of noref_0 (re-saved JPEG, labeled grade 4 vs grade 0).
    with Image.open(images_dir / "noref_0.png") as img:
        img.save(images_dir / "noref_0_conflict.jpg", format="JPEG", quality=98)
    rows.append({"id_code": "noref_0_conflict", "diagnosis": 4})

    # Corrupt file and missing file.
    (images_dir / "bad_img.png").write_bytes(b"corrupt-bytes-not-png")
    rows.append({"id_code": "bad_img", "diagnosis": 2})
    rows.append({"id_code": "missing_img", "diagnosis": 1})

    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report_path = tmp_path / "data_report.json"
    splits_path = tmp_path / "splits.csv"
    report = run_data_check(
        csv_path=csv_path,
        images_dir=images_dir,
        report_path=report_path,
        splits_path=splits_path,
        conflict_policy="drop",
    )

    assert report["corrupt_file_count"] == 1
    assert report["missing_image_count"] == 1
    assert report["duplicate_cluster_count"] == 2
    assert report["binary_conflict_cluster_count"] == 1

    splits_df = pd.read_csv(splits_path)
    # Conflicting noref_0 cluster (2 rows) dropped -> 22 valid rows - 2 = 20 rows.
    assert "noref_0" not in set(splits_df["id_code"])
    assert "noref_0_conflict" not in set(splits_df["id_code"])

    # Consistent duplicate pair ref_0 and ref_0_dup must stay in the exact same split.
    ref0_splits = splits_df.loc[
        splits_df["id_code"].isin(["ref_0", "ref_0_dup"]), "split"
    ].unique()
    assert len(ref0_splits) == 1

    # No group_id may cross splits.
    group_split_counts = splits_df.groupby("group_id")["split"].nunique()
    assert int(group_split_counts.max()) == 1
    assert set(splits_df["split"].unique()) == {"train", "val", "test"}


def test_keep_max_conflict_policy_retains_cluster_at_highest_severity(tmp_path: Path) -> None:
    images_dir = tmp_path / "train_images"
    images_dir.mkdir()
    rows = []

    for i in range(10):
        code = f"noref_{i}"
        _save_unique_image(images_dir / f"{code}.png", seed=300 + i)
        rows.append({"id_code": code, "diagnosis": 0})

    for i in range(10):
        code = f"ref_{i}"
        _save_unique_image(images_dir / f"{code}.png", seed=400 + i)
        rows.append({"id_code": code, "diagnosis": 2})

    # Exact duplicate of noref_0 with grade 4 conflict.
    (images_dir / "noref_0_copy.png").write_bytes((images_dir / "noref_0.png").read_bytes())
    rows.append({"id_code": "noref_0_copy", "diagnosis": 4})

    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    splits_path = tmp_path / "splits.csv"
    run_data_check(
        csv_path=csv_path,
        images_dir=images_dir,
        report_path=tmp_path / "data_report.json",
        splits_path=splits_path,
        conflict_policy="keep_max",
    )

    splits_df = pd.read_csv(splits_path)
    conflict_rows = splits_df[splits_df["id_code"].isin(["noref_0", "noref_0_copy"])]
    assert len(conflict_rows) == 2
    assert set(conflict_rows["refer"]) == {1}
    assert set(conflict_rows["diagnosis"]) == {4}
    assert conflict_rows["split"].nunique() == 1


def test_distinct_circular_fundus_images_do_not_chain_into_duplicate_cluster(tmp_path: Path) -> None:
    from PIL import ImageDraw

    images_dir = tmp_path / "train_images"
    images_dir.mkdir()
    rows = []
    rng = np.random.default_rng(123)

    for i in range(20):
        img = Image.new("RGB", (256, 256), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((16, 16, 240, 240), fill=(170, 85, 35))
        # Vary optic disc position & vessel geometry so each eye is distinct despite same circle.
        dx = int(rng.integers(-60, 60))
        dy = int(rng.integers(-60, 60))
        draw.ellipse((110 + dx, 110 + dy, 146 + dx, 146 + dy), fill=(240, 195, 110))
        for _ in range(5):
            x2 = int(rng.integers(40, 215))
            y2 = int(rng.integers(40, 215))
            draw.line([(128 + dx, 128 + dy), (x2, y2)], fill=(95, 25, 15), width=4)
        code = f"eye_{i}"
        img.save(images_dir / f"{code}.png")
        rows.append({"id_code": code, "diagnosis": 0 if i < 10 else 2})

    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = run_data_check(
        csv_path=csv_path,
        images_dir=images_dir,
        report_path=tmp_path / "report.json",
        splits_path=tmp_path / "splits.csv",
    )
    assert report["duplicate_cluster_count"] == 0
    assert report["clean_images_after_conflict_handling"] == 20
