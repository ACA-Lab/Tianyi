# Kohaku XL Epsilon on MLU590

[Kohaku XL Epsilon](https://huggingface.co/KBlueLeaf/Kohaku-XL-Epsilon/tree/027c49d8639f637a6e5009ea975e046f58b3d8ff) is an SDXL model for anime illustrations. The first run downloads the FP16 Diffusers weights. Both platforms use the [same settings](../../../models/kohaku_xl_epsilon/config.json) for 512 × 512 images, 50 Euler steps, guidance 7.5 and a CPU random generator.

## Inference

Run this once on an A100 with PyTorch 2.6.0+cu124. Share the resulting `$HF_HOME/tianyi/a100-fp16/gelu.bin` and `$HF_HOME/tianyi/a100-ernie/rsqrt.bin` with the MLU host. These tables preserve GELU and LayerNorm rounding in the second text encoder and the UNet.

```bash
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

From the repository root on the MLU host, run the following command.

```bash
bash tianyi/platforms/MLU_590/kohaku_xl_epsilon/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_epsilon/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model kohaku_xl_epsilon
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU evaluator averages the single-object and two-object accuracies. Both platforms scored **0.13125**.
