# In-Context LoRA for Couple Profiles on MLU590

[In-Context LoRA for Couple Profiles](https://huggingface.co/ali-vilab/In-Context-LoRA/tree/16dae427a8509229309b85bc5345dfeffee5fc2e)
generates two related profile illustrations side by side with FLUX.1-dev. This [preset](../../../models/ic_lora_couple_profile/config.json)
uses the author's 2048 × 1024 canvas. Describe the two sides with `[LEFT]` and `[RIGHT]`.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 2048 × 1024.

```sh
bash tianyi/platforms/MLU_590/ic_lora_couple_profile/run.sh \
    --prompt 'Two cartoon owls at night. [LEFT] An owl in a scarf looks right. [RIGHT] An owl in a hat looks left.' --seed 42 --output /outputs/ic_lora_couple_profile.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The evaluator sends the original prompts without a layout prefix.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ic_lora_couple_profile
```
