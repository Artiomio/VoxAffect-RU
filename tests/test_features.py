"""Regression tests for feature extraction without real training data."""

import numpy as np
import pytest
import soundfile as sf

from src.features import extract_feature_vector, extract_log_mel


@pytest.fixture
def sine_wave(tmp_path):
    sample_rate = 8_000
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = 0.25 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "tone.wav"
    sf.write(path, waveform, sample_rate)
    return path


def test_log_mel_uses_librosa_defaults_when_fft_args_are_omitted(sine_wave):
    # Previously this path passed n_fft=None and raised ParameterError.
    features = extract_log_mel(
        sine_wave, sample_rate=8_000, duration=1.0, n_mels=32
    )
    assert features.ndim == 2
    assert features.shape[0] == 32
    assert features.shape[1] > 0
    assert np.isfinite(features).all()
    assert abs(float(features.mean())) < 1e-4


def test_log_mel_explicit_fft_and_hop_preserve_expected_shape(sine_wave):
    features = extract_log_mel(
        sine_wave,
        sample_rate=8_000,
        duration=1.0,
        n_mels=40,
        n_fft=512,
        hop_length=128,
    )
    assert features.shape == (40, 63)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_compact_features_have_stable_dimension(sine_wave):
    vector, names = extract_feature_vector(sine_wave, sample_rate=8_000)
    assert vector.shape == (48,)
    assert len(names) == 48
    assert len(set(names)) == 48
    assert np.isfinite(vector).all()


def test_silent_audio_produces_finite_log_mels(tmp_path):
    audio_path = tmp_path / "silence.wav"
    sf.write(audio_path, np.zeros(8_000, dtype=np.float32), 8_000)
    features = extract_log_mel(
        audio_path, sample_rate=8_000, duration=1.0, n_mels=24
    )
    assert features.shape[0] == 24
    assert np.isfinite(features).all()
