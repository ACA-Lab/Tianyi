# In-Context LoRA for Couple Profiles on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/ali-vilab/In-Context-LoRA) and [A100 settings](../../../models/in_context_lora_couple_profile/config.json).

```bash
bash tianyi/platforms/Ascend_910B/in_context_lora_couple_profile/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/in_context_lora_couple_profile/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model in_context_lora_couple_profile
```
