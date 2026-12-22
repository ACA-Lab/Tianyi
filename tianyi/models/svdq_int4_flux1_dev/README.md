# SVDQuant INT4 FLUX.1-dev

SVDQuant compresses the FLUX.1-dev text-to-image transformer to 4-bit weights and activations. Nunchaku 1.0.1 loads the two-file INT4 transformer on one A100. The launcher downloads the [quantized weights](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/tree/0c824f154235c9fbddff83e8c495d833217cd76c) from Hugging Face and the [base components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) from ModelScope.

## Inference

The [author's example](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/blob/3af964b97d298d4ed9da753edcc1ba3b322031f2/README.md) uses 50 steps and guidance 3.5. Both platforms share the [1024 × 1024 settings](config.json) and generate initial noise on the CPU from the same seed.

```bash
bash tianyi/models/svdq_int4_flux1_dev/run.sh \
    --prompt "a photo of a bench in a snow-covered park" --seed 42 --output /outputs/bench.png
```

## GenEval

The [evaluation](../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts, then runs the detector and averages the two category scores. A100 scored **0.84375**.

```bash
python3 evaluation/geneval/evaluate.py --model svdq_int4_flux1_dev
```
