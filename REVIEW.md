# AR-VAE Code Review

**Reviewer**: Claude  
**Date**: 2026-04-12  
**Scope**: Full codebase review against CLAUDE.md specification

## Summary

Overall code quality is **high**. Clean architecture, proper separation of
concerns, thorough test coverage of all 5 CLAUDE.md sanity checks, and
thoughtful engineering choices (log-space gates, Augmented Lagrangian, LPIPS
fp32 forcing). The main gap is the missing `data` module which blocks training.

---

## P0 — Blocking

### 1. `ar_vae/data/` module is missing

`train.py` and `eval.py` both `from .data import build_dataloader`, but the
`ar_vae/data/` directory does not exist. Training and evaluation cannot run.

**Files affected**: `ar_vae/train.py:14`, `ar_vae/eval.py:13`  
**Action**: Implement `ar_vae/data/__init__.py` + `ar_vae/data/imagenet.py`
with `build_dataloader`, ImageNet-100 dataset class, and a synthetic fallback
for tests (the `synthetic_fallback` kwarg is already threaded through the
training code).

---

## P1 — Correctness / Functionality

### 2. PSNR assumes [0, 1] pixel range but inputs are ImageNet-normalised

`eval.py:39-41` uses `max_val = 1.0` in the PSNR formula. Model I/O is in
ImageNet-normalised space (mean ≈ 0, std ≈ 0.2–0.5), so absolute dB values
are meaningless and incomparable with literature.

**Fix**: Denormalise to [0, 1] before computing PSNR, or document that values
are relative-only.

### 3. `adaptivity_split` runs the frozen encoder twice per batch

`eval.py:82-84` calls `model.encoder(x)` for the complexity proxy, then
`model(x)` calls it again internally. Wasteful but not incorrect.

**Fix**: Either return `patches` from `model.forward`, or compute the
complexity proxy from `out["latent_hidden"]` statistics.

### 4. Matryoshka loss gradient only flows through decoder

`ar_vae_loss.py:89-92` reuses the main forward's `z_tilde` and directly calls
`model.decoder(z_tilde_k)`. This is an intentional optimisation (well
documented), but it means the Matryoshka signal **does not backprop** into
mixed_attn / z_proj / gate — the modules that determine information priority
ordering.

This deviates from the CLAUDE.md spec (`model(x, prefix_len=k)`) which would
propagate gradients end-to-end.

**Impact**: Potentially weaker information-priority learning. If `shuffle_test`
shows minimal degradation after training, consider reverting to the full
`model(x, prefix_len=k)` call for the Matryoshka path.

---

## P2 — Performance / Operations

### 5. TensorBoard writes ~42 scalars every step (200k steps → ~8M events)

`train.py:349` calls `tb_logger.log_step()` unconditionally every step. Inside
`log_step`, a loop writes one scalar per gate position (32) plus ~10 standard
scalars.

**Fix**: Move per-position gate scalars and histogram to every `log_every`
steps. Keep only core scalars (total, l1, avg_length, beta) at every-step
frequency.

### 6. Hardcoded absolute paths in config

`configs/default.yaml:14,51` contain `/mnt/AR-VAE/...` paths that won't exist
on other machines.

**Fix**: Use environment variables or relative paths with a comment to override.

### 7. `image_size` defined in both `model` and `data` config sections

If one is changed without the other, a dimension mismatch will occur silently
at the data→encoder boundary.

**Fix**: Single source of truth — reference `model.image_size` from the data
pipeline, or unify into a top-level key.

---

## P3 — Minor

### 8. `checkpoint.py` ignores `missing` keys on load

`load_checkpoint` captures `missing` from `load_state_dict(strict=False)` but
never inspects it. New modules added in future code changes would silently load
with random weights.

**Fix**: Filter out `encoder.backbone.*` from `missing`, then log any remainder
as a warning.

### 9. `prefix_len` error message is fine (confirmed)

`ar_vae.py:112-114` allows `prefix_len ∈ [0, T_max]` inclusive. When
`prefix_len == T_max`, the mask is all-ones (no truncation) — correct no-op
behaviour. Error message matches the check.

---

## Architecture Highlights (keep as-is)

| Design | Location | Why it's good |
|--------|----------|---------------|
| Log-space cumulative sigmoid | `gate.py:36-37` | Numerically stable, healthier gradients at large t |
| Augmented Lagrangian (ρ/2 term) | `ar_vae_loss.py:109` | Solves beta cold-start beyond CLAUDE.md spec |
| `_temporarily_eval` context manager | `inference.py:11-26` | Prevents silent eval-mode leak in training |
| `PerceptualLoss.train()` override | `perceptual.py:87-96` | Keeps BN stats frozen in LPIPS backbone |
| `DINOv3Encoder.train()` override | `encoder.py:60-65` | Frozen backbone always in eval mode |
| LPIPS forced to fp32 under autocast | `perceptual.py:103-104` | Avoids bf16 BatchNorm noise |
| No clamp before LPIPS | `perceptual.py:28-32` | Preserves gradient on out-of-range pixels |
| LengthWatchdog | `train.py:135-182` | Catches "beta stuck at 0" silent failure |
| `validate_loss_config` | `train.py:185-212` | Startup guard against accidental LPIPS disable |
| Attention mask as non-persistent buffer | `mixed_attention.py:149-153` | Auto device-sync, no state_dict pollution |

## Test Coverage

| CLAUDE.md Sanity Check | Test | Status |
|------------------------|------|--------|
| Mask correctness (causal isolation) | `test_mask.py::test_latent_causality_via_perturbation` | Implemented |
| Gate monotonicity | `test_gate.py::test_monotonicity` + `test_model_end_to_end.py::test_gates_monotonic` | Implemented |
| End-to-end gradient routing | `test_model_end_to_end.py::test_gradient_routing` | Implemented |
| Prefix truncation equivalence | `test_model_end_to_end.py::test_prefix_truncation_matches_zeroing` | Implemented |
| Beta update direction | `test_loss.py::test_beta_increases/decreases` | Implemented |

Additional coverage: quadratic penalty gradient test, beta eval freeze, inference mode protection, visualisation smoke tests. Quality is good.

## Recommended Fix Priority

1. **Implement `ar_vae/data/` module** (P0 — blocks training)
2. **Fix PSNR input range** (P1 — evaluation numbers are incorrect)
3. **Throttle TB write frequency** (P2 — disk/perf impact at scale)
4. **Decide Matryoshka gradient strategy** (P1 — needs experiment to confirm)
