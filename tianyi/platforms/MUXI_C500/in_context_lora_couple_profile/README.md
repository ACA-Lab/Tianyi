# In-Context LoRA Couple Profile on MetaX C500

Couple Profile is a FLUX.1-dev adapter for generating paired profile images
from a text prompt. It uses BF16 with model CPU offload. The adapter
generates a 2048 × 1024 image in 20 steps with guidance 3.5 and a maximum
sequence length of 256. Use `[LEFT]` and `[RIGHT]` to describe each side.

## Inference

[Build the shared C500 image](../README.md#setup) and run from the repository
root. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
and the [Couple Profile adapter](https://huggingface.co/ali-vilab/In-Context-LoRA/blob/16dae427a8509229309b85bc5345dfeffee5fc2e/couple-profile.safetensors).

```sh
bash tianyi/platforms/MUXI_C500/in_context_lora_couple_profile/run.sh \
  --prompt 'Two woodland portraits. [LEFT] A fox in a red scarf. [RIGHT] A rabbit in a green vest.' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42 through 141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model in_context_lora_couple_profile
```
