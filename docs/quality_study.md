# Fixed-student quality comparison

This study compares four ways of fine-tuning the same residual C64/B16 8× GAN (1,665,283 parameters). It retains the accepted model as the reference.

| Arm | Additional supervision | Quantization |
|---|---|---|
| ordinary | Existing GAN losses | Post-training INT8 |
| qat | Existing GAN losses | Quantization-aware training |
| distill | Teacher-output L1 | Post-training INT8 |
| distill_qat | Teacher-output L1 | Quantization-aware training |

All arms share initial student weights, seed, data, fresh optimizers and discriminator. Effective batch is two and initial learning rate is 0.00001. Validation runs every 1,000 updates. Eligible checkpoints keep L1 within 5% of the reference in both observation modes. The scheduler halves learning rates after four stagnant validations (0.2% LPIPS improvement threshold, after 5,000 updates), then stops after eight at the 0.00000125 floor. It keeps the best eligible checkpoint.

## Teacher and quantization

The teacher screen compares larger 8× candidates on both validation observation modes. A teacher must improve LPIPS in both and keep L1 within 5% of the student. Distillation uses teacher-output L1 at weight 0.2. QAT simulates symmetric per-output-channel weight quantization and affine per-tensor activation quantization; ranges freeze after 1,000 updates. Straight-through gradients permit training through rounding. No architecture pruning is used.

## Export and compare

```sh
python -m tinysr.training.quality_study common --study STUDY
python -m tinysr.conversion.quality_export prepare --study STUDY --arm qat --output BRIDGE
python -m tinysr.conversion.quality_export convert --bridge BRIDGE --output EXPORT
python -m tinysr.evaluation.quality_integer --study STUDY --output INTEGER_REVIEW --models accepted=ACCEPTED_INT8 ordinary=ORDINARY_INT8 qat=QAT_INT8 distill=DISTILL_INT8 distill_qat=DISTILL_QAT_INT8
```

Repeat export for each arm. Use `--step` at a common saved update for equal-training comparisons, or the default `best.pt` for best-validation comparisons. Conversion uses TensorFlow CPU; evaluation runs whole-face integer kernels and reports L1, PSNR and LPIPS. `--count 2` is a smoke check. The reserved test split is excluded. No model is installed automatically.

## Cluster execution

Use a separate frozen checkout. Set `TINYSR_PYTHON`, `TINYSR_WORKSPACE`, `TINYSR_SOURCE_CAMPAIGN`, `TINYSR_QUALITY_STUDY` and `TINYSR_PAUSE_RECEIPT`, then run `bash scripts/quality_launch.sh`. The launcher checks older SR jobs, holds them and requests checkpointed pauses before submitting the study. It excludes unrelated jobs. Do not submit competing SR jobs during the hold window.

```sh
python -m tinysr.training.priority_jobs status --receipt PAUSE_RECEIPT
python -m tinysr.training.quality_study status --study STUDY
python -m tinysr.training.priority_jobs release --receipt PAUSE_RECEIPT
```

Release restores only holds created by the receipt. Keep original job IDs and source directories. Each arm saves progress, resume checkpoints and `metrics_only.zip`; an explicit `stop.request` pauses without automatic requeue. Clear it before requeuing.

References: [Slurm control](https://slurm.schedmd.com/scontrol.html), [TensorFlow fake quantization](https://www.tensorflow.org/api_docs/python/tf/quantization/fake_quant_with_min_max_vars_per_channel).
