# iMontage

The runner uses iMontage in text-to-image mode with an empty reference list. It downloads the iMontage transformer and the FastHunyuan text encoders and VAE. Single-A100 inference uses a BF16 transformer, CPU offload, 50 steps and 768 × 768 output. [Author code](https://github.com/Kr1sJFU/iMontage/tree/ea5cff4b1525cac9fc046e12be7d35693dca388a) · [Checkpoint](https://huggingface.co/Kr1sJ/iMontage/tree/ce35ca99cea019e6efea7aa27810cef3ffaa7704)

```bash
GPU_ID=0 tianyi/models/imontage/run.sh \
  --prompt "a photo of a clock" --seed 42 --output /outputs/clock.png
```

```bash
GPU_ID=0 python3 evaluation/geneval/evaluate.py --model imontage
```

The archived run scored **0.7873774509803922** on a model-specific set of 100 official GenEval prompts, balanced across six categories. The row numbers in [config.json](config.json) preserve the archive order and seeds 42–141. The score is the unweighted mean of the six Mask2Former category accuracies. [GenEval prompts and evaluator](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)
