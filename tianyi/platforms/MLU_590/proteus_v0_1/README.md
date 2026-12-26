# Proteus v0.1 on MLU590

[Proteus v0.1](https://huggingface.co/dataautogpt3/ProteusV0.1/tree/df03cdcf9710582988b9ceb2bde3059a3f5401a9)
is an SDXL text-to-image model. The first run downloads the Diffusers components
from Hugging Face, including both text encoders and the bundled VAE.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The [A100 configuration](../../../models/proteus_v0_1/config.json) sets FP16,
1024 × 1024 pixels, 20 KDPM2 Ancestral steps, guidance 7 and a fixed negative
prompt. The MLU generator supplies the noise.

```sh
bash tianyi/platforms/MLU_590/proteus_v0_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_1/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model proteus_v0_1
```

The [GenEval run](../../../../evaluation/geneval/README.md) uses the first
100 prompts with seeds 42–141. The CPU detector counted 80/80 single-object
and 16/20 two-object prompts as correct. Both platforms scored **0.90**.
