# In-Context LoRA Couple Profile on MetaX C500

Couple Profile is a FLUX.1-dev adapter for generating paired profile images
from a text prompt. It uses BF16 with model CPU offload. The A100 and C500
runs both generate 1024 × 512 images in 20 steps with guidance 3.5 and a
maximum sequence length of 256.

[Build the shared C500 image](../README.md#setup) and run from the repository
root. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
and the [Couple Profile adapter](https://huggingface.co/ali-vilab/In-Context-LoRA/blob/16dae427a8509229309b85bc5345dfeffee5fc2e/couple-profile.safetensors).

```sh
bash tianyi/platforms/MUXI_C500/in_context_lora_couple_profile/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42 through 141. The launcher enables the A100 random sequence on
C500 during generation. The overall scores were 0.93125 on A100 and 0.93750
on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model in_context_lora_couple_profile
```
