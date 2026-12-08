# VoxAffect-RU: reliability checks

This document describes the *engineering* regression suite, not a new model
benchmark. The published macro F1 of 0.8475 is unchanged.

## Scope of this change

- Repair `extract_log_mel()` when FFT parameters are omitted. Passing explicit
  `None` to librosa is not the same as using its defaults; the old path raised
  `ParameterError` on librosa 0.11.0.
- Keep explicit `n_fft`, `hop_length`, and `win_length` behavior intact.
- Exercise label mapping, class balancing, and deterministic subset selection.
- Exercise acoustic feature shape and finite values using synthetic WAV files.
- Exercise cache write/read consistency with non-pickle NPZ storage.
- Verify that a compact CNN accepts a batched spectrogram and returns logits.
- Check FastAPI health, request validation, and prediction route contracts.
- Run these checks automatically on GitHub pushes and pull requests.

## What these tests deliberately do not prove

1. They do not retrain a model or independently reproduce the stated F1 score.
2. They do not measure cross-speaker or cross-dataset generalization.
3. They do not demonstrate production latency, throughput, or monitoring.
4. They do not verify real microphone quality or full UI browser interaction.
5. The demo requires a locally available checkpoint; no model weights are
   included in the repository.
6. Current model evaluation uses a single seed/split. More robust uncertainty
   estimates would require repeated seeds and/or group-aware splits when
   reliable speaker/source identifiers exist.

## Local test command

```bash
python -m pip install -r requirements.txt
# Install a platform-compatible PyTorch first.
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The CI workflow installs PyTorch using its CPU-only index.

## Follow-up engineering work

- Serialize inference configuration, including selected validation threshold,
  alongside the model checkpoint instead of hard-coding demo settings.
- Establish documented speaker/source split rules if appropriate metadata is
  available and run confidence intervals across repeated seeds.
- Add a separate, optional end-to-end benchmark using a licensed local DUSHA
  copy, without checking audio, model weights, or user data into Git.

The goal of this PR is to make a small but reliable safety net before deeper
model and inference refactoring.
