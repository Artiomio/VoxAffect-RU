"""Cheap CPU-only model and cache smoke tests."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.build_logmel_cache import save_logmel_cache
from src.logmel_cache import load_logmel_cache
from src.train_cnn_logmel import CompactLogMelCNN, parse_channels, parse_kernel_size


def test_compact_cnn_forward_has_two_class_logits():
    model = CompactLogMelCNN(
        channels=[4, 8],
        input_shape=(16, 32),
        pool_output_size=2,
        classifier_hidden_size=16,
        num_classes=2,
    ).eval()
    with torch.no_grad():
        logits = model(torch.zeros((3, 1, 16, 32), dtype=torch.float32))
    assert tuple(logits.shape) == (3, 2)
    assert torch.isfinite(logits).all()


def test_training_cli_validates_architecture_arguments():
    assert parse_channels("8,16,32") == [8, 16, 32]
    assert parse_kernel_size("3,5") == (3, 5)
    with pytest.raises(SystemExit, match="positive integers"):
        parse_channels("8,0")
    with pytest.raises(SystemExit, match="odd sizes"):
        parse_kernel_size("2")


def test_logmel_cache_roundtrip_without_pickle(tmp_path):
    tensors = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    labels = np.array([0, 1], dtype=np.int64)
    rows = pd.DataFrame({"audio_path": ["a.wav", "b.wav"], "target_label": [0, 1]})
    metadata = {"sample_rate": 16_000, "n_mels": 3, "seed": 42}
    path = save_logmel_cache(tmp_path / "cache.npz", tensors, labels, rows, metadata)
    loaded_x, loaded_y, loaded_rows, loaded_meta = load_logmel_cache(path)

    np.testing.assert_array_equal(loaded_x, tensors)
    np.testing.assert_array_equal(loaded_y, labels)
    pd.testing.assert_frame_equal(loaded_rows, rows)
    assert loaded_meta == metadata
