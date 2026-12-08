"""Check emotion label semantics and deterministic class balancing."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.make_subset import make_subset, map_label


@pytest.mark.parametrize(
    ("label", "task", "expected"),
    [
        ("POSITIVE", "binary", 1),
        ("Angry", "binary", 0),
        ("sad", "binary", 0),
        ("neutral", "binary", None),
        ("unknown", "binary", None),
        ("neutral", "3class", "neutral"),
        ("Happy", "3class", "positive"),
        ("sadness", "3class", "negative"),
        ("neutral", "neutral_vs_emotional", 0),
        ("sad", "neutral_vs_emotional", 1),
        ("sad", "neutral_vs_active_emotional", None),
        ("angry", "neutral_vs_active_emotional", 1),
    ],
)
def test_label_mapping(label, task, expected):
    assert map_label(label, task) == expected


def test_balanced_subsets_are_repeatable(tmp_path):
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    labels = ["positive"] * 6 + ["angry"] * 3 + ["sad"] * 3 + ["neutral"] * 4
    pd.DataFrame(
        {"file_name": [f"clip_{index}.wav" for index in range(len(labels))], "label": labels}
    ).to_csv(data_dir / "train.csv", index=False)

    def run(output_name):
        args = SimpleNamespace(
            data_dir=str(data_dir),
            split="train",
            task="binary",
            samples_per_class=3,
            seed=42,
            keep_missing_audio=True,
            output=str(tmp_path / output_name),
        )
        return pd.read_csv(make_subset(args))

    first = run("first.csv")
    second = run("second.csv")
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 6
    assert first["target_label"].value_counts().to_dict() == {1: 3, 0: 3}
    assert "neutral" not in set(first["source_label"])
    assert set(first["task"]) == {"binary"}


def test_subset_requires_a_label_column(tmp_path):
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    pd.DataFrame({"file_name": ["a.wav"]}).to_csv(data_dir / "train.csv", index=False)
    args = SimpleNamespace(
        data_dir=str(data_dir),
        split="train",
        task="binary",
        samples_per_class=2,
        seed=42,
        keep_missing_audio=True,
        output=str(tmp_path / "output.csv"),
    )
    with pytest.raises(SystemExit, match="missing required columns"):
        make_subset(args)
