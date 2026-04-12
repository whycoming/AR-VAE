# Experiment Review 2026-04-12

## Summary

This run completed successfully from an engineering perspective, but it does
not represent the intended "full" AR-VAE experiment.

The model learned reconstruction, but the two core method claims we care about
were not properly exercised:

1. VGG-based perceptual training was not active.
2. The adaptive length constraint (`beta`) never became active.

As a result, the run is useful as a stability / throughput / reconstruction
baseline, but not as evidence for the full method.

## What Happened

The actual training config used was
[`ar_vae/configs/train_local_minimagenet.yaml`](/mnt/AR-VAE/ar_vae/configs/train_local_minimagenet.yaml).

Key settings:

- `lpips_weight: 0.0`
- `lpips_net: vgg`
- `strict_lpips: false`
- `target_length: 8.0`
- `batch_size: 48`

The critical issue is that `lpips_net: vgg` was present in the config, but
`lpips_weight` was set to zero, so perceptual loss was completely disabled.

In the loss implementation, LPIPS is skipped when `lpips_weight <= 0.0`, so
this run was effectively:

- `L1`
- `matryoshka auxiliary reconstruction`
- length penalty term with `beta`

but not VGG-LPIPS training.

## Main Problems

### 1. Perceptual Loss Was Not Used

The run did not include perceptual supervision.

Relevant config:

- [`ar_vae/configs/train_local_minimagenet.yaml:19`](/mnt/AR-VAE/ar_vae/configs/train_local_minimagenet.yaml:19)

Relevant code:

- [`ar_vae/losses/ar_vae_loss.py:124`](/mnt/AR-VAE/ar_vae/losses/ar_vae_loss.py:124)

Consequence:

- The run cannot be used to claim performance for the intended VGG-perceptual
  version of the method.
- Logged `lpips=0.0000` values were expected under this config and were not a
  transient failure.

### 2. `beta` Never Became Active

The run used:

- [`ar_vae/configs/train_local_minimagenet.yaml:18`](/mnt/AR-VAE/ar_vae/configs/train_local_minimagenet.yaml:18)

with:

- `target_length: 8.0`

But the observed `avg_length` late in training stabilized around `3.52`.

Relevant final log:

- [`outputs/train.log:4153`](/mnt/AR-VAE/outputs/train.log:4153)

The update rule is:

- `beta += beta_lr * (avg_length - target_length)`
- then clamp to `[0, beta_max]`

Relevant code:

- [`ar_vae/losses/ar_vae_loss.py:104`](/mnt/AR-VAE/ar_vae/losses/ar_vae_loss.py:104)
- [`ar_vae/losses/ar_vae_loss.py:106`](/mnt/AR-VAE/ar_vae/losses/ar_vae_loss.py:106)

Because `avg_length < target_length` throughout training, `beta` stayed pinned
at zero. So the nominal adaptive length control existed in code, but had no
effect in practice for this run.

### 3. Method-Specific Behavior Was Not Demonstrated

The run does show that the architecture can learn reconstruction.

But the stronger method claims were not supported:

- complex samples did not reliably use longer effective lengths
- shuffling latent order produced almost no degradation in the sampled check
- the "ordered adaptive compression" story was therefore weak

This means the run is not enough to support claims about:

- adaptive allocation of latent budget by complexity
- strong ordering prior in the latent sequence

### 4. Dataset + Objective Likely Hid the Intended Advantages

This run used mini-ImageNet.

That is acceptable for:

- pipeline validation
- convergence validation
- checking whether longer prefixes improve reconstruction

But it is weaker for:

- demonstrating adaptive length allocation
- demonstrating strong sequence ordering effects
- demonstrating perceptual quality advantages

Reasons:

- many samples are still classification-style object-centric images
- complexity variation may be too limited for the gate policy to separate easy
  and hard examples clearly
- LPIPS was disabled, so perceptual improvements could not be emphasized

## What Still Worked

This run is not worthless. It still established useful facts:

- training was stable through completion
- final checkpoint was written:
  [`outputs/ckpt_final.pt`](/mnt/AR-VAE/outputs/ckpt_final.pt)
- training finished cleanly:
  [`outputs/train.log:4154`](/mnt/AR-VAE/outputs/train.log:4154)
- reconstruction quality improved substantially over training
- large-batch single-GPU training was feasible and efficient on the RTX 4090

Selected training points:

- step `5000`: `l1=0.7548`, `total=1.1322`
- step `10000`: `l1=0.4963`, `total=0.7568`
- step `20000`: `l1=0.3747`, `total=0.5803`
- step `60000`: `l1=0.2628`, `total=0.3942`
- step `120000`: `l1=0.2004`, `total=0.3139`
- step `199950`: `l1=0.1754`, `total=0.2783`

Relevant log anchors:

- [`outputs/train.log:122`](/mnt/AR-VAE/outputs/train.log:122)
- [`outputs/train.log:222`](/mnt/AR-VAE/outputs/train.log:222)
- [`outputs/train.log:422`](/mnt/AR-VAE/outputs/train.log:422)
- [`outputs/train.log:1354`](/mnt/AR-VAE/outputs/train.log:1354)
- [`outputs/train.log:2554`](/mnt/AR-VAE/outputs/train.log:2554)
- [`outputs/train.log:4153`](/mnt/AR-VAE/outputs/train.log:4153)

Throughput was also good:

- about `6.53 step/s`
- about `8.29h` for the main final run

## Engineering Gaps Identified

### 1. Training Allowed Silent Goal Drift

Before guardrails were added, a config with `lpips_weight: 0.0` could run to
completion without an explicit startup failure, even though that invalidated
the intended experiment.

### 2. Evaluation Coupled LPIPS Download to the Entire Eval Path

The original eval path always instantiated `PerceptualLoss`, which meant
evaluation could fail just because the external backbone download failed.

### 3. Config Naming Was Not Explicit Enough

`train_local_minimagenet.yaml` sounds like a local-data variant, but its real
semantic meaning was closer to:

- local
- mini-ImageNet
- no-LPIPS
- lightweight / ablation-style training

That distinction was too easy to miss.

## Guardrails Added After the Run

The following protections were added after this experiment:

### Training Guardrail

Training now refuses to start if `lpips_weight <= 0.0`, unless the operator
explicitly passes:

- `--allow-no-lpips`

This forces ablation-style runs to be intentional.

Relevant file:

- [`ar_vae/train.py`](/mnt/AR-VAE/ar_vae/train.py)

### Evaluation Guardrail

Evaluation now supports:

- `--with-lpips`
- `--no-with-lpips`

and no longer has to instantiate LPIPS unconditionally.

Relevant file:

- [`ar_vae/eval.py`](/mnt/AR-VAE/ar_vae/eval.py)

### Regression Tests

Guard tests were added to prevent this class of mistake from returning.

Relevant file:

- [`tests/test_train_eval_guards.py`](/mnt/AR-VAE/tests/test_train_eval_guards.py)

## Practical Interpretation of This Run

This run can be used as evidence for:

- codepath stability
- convergence of the reconstruction objective
- feasibility of large-batch single-GPU training
- prefix-length vs reconstruction trend

This run should not be used as evidence for:

- VGG-perceptual AR-VAE performance
- adaptive `beta`-controlled compression
- complexity-aware length allocation
- strong latent ordering behavior

## Recommended Next Run

### Objective

Run the actual intended method:

- VGG LPIPS enabled
- strict LPIPS availability
- target length chosen so `beta` must participate

### Concrete Changes

1. Use a formal config with:
   - `lpips_weight > 0`
   - `lpips_net: vgg`
   - `strict_lpips: true`
2. Set `target_length` near the model's natural operating point:
   - start with `3.0` to `4.0`, not `8.0`
3. Run a short probe first:
   - `1k` to `5k` steps
   - inspect `avg_length` and `beta`
4. Only launch the long run once:
   - LPIPS is confirmed active
   - `beta` is confirmed non-trivial
5. Consider a dataset or benchmark that better exposes:
   - complexity variation
   - perceptual differences
   - ordering/adaptive-length advantages

## Bottom Line

The run was not useless, but it was not the intended full experiment.

It established that the model trains and reconstructs.
It did not establish that the full VGG-LPIPS + adaptive-length AR-VAE method
works as intended.
