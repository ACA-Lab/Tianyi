# LittleStepMix v1 on MLU590

LittleStepMix v1 is a merged Stable Diffusion 1.5 checkpoint for text-to-image
generation. Its text encoder, UNet and VAE all run in FP16.

## Inference

Run from the repository root. The first run fetches
[`LittleStepMix_v1.safetensors`](https://huggingface.co/sazyou-roukaku/LittleStepMix/tree/4504a17252eea02003183cdcf123aa49b2e36bb2)
from Hugging Face and the SD 1.5 configuration from ModelScope.
The [A100 settings](../../../models/little_step_mix_v1/config.json) use 50 DDIM steps,
guidance 7.5 and a CPU generator at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/little_step_mix_v1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/little_step_mix_v1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model little_step_mix_v1
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141. The CPU evaluator averages the accuracies for 80 single-object and
20 two-object prompts. Both platforms scored **0.81875**.
