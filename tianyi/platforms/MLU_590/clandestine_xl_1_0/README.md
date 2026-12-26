# Clandestine XL 1.0 on MLU590

[Clandestine XL 1.0](https://huggingface.co/yodayo-ai/clandestine-xl-1.0/tree/28b7fcc69971b5da1d01ced0be17c67ec9078a07) is a text-to-image model based on SDXL. The first run downloads its FP16 components from Hugging Face. Both platforms use the [same configuration](../../../models/clandestine_xl_1_0/config.json) to generate 512 × 512 images with 50 Euler steps and guidance 7.5.

## Inference

If the shared cache is empty, run this once on an A100 with PyTorch 2.6.0+cu124. Make `$HF_HOME/tianyi/a100-fp16/gelu.bin` and `$HF_HOME/tianyi/a100-ernie/rsqrt.bin` available at the same paths on the MLU host. These tables preserve the rounding used by GELU and LayerNorm.

```bash
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

From the repository root on the MLU host, generate a single image.

```bash
bash tianyi/platforms/MLU_590/clandestine_xl_1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/clandestine_xl_1_0/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model clandestine_xl_1_0
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images using a CPU random generator with seeds 42–141. The CPU detector counted 69/80 single objects and 7/20 two-object prompts as correct on MLU590. Mean category accuracy was **0.60625** on MLU590 and **0.59375** on A100.
