# In-Context LoRA Couple Profile

The A100 run uses FLUX.1-dev in BF16 with model CPU offload and generates 1024 × 512 images in 20 steps at guidance scale 3.5. [Published adapter](https://huggingface.co/ali-vilab/In-Context-LoRA/tree/16dae427a8509229309b85bc5345dfeffee5fc2e) · [Inference settings](config.json)

\`\`\`bash
bash tianyi/models/in_context_lora_couple_profile/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/in_context_lora_couple_profile/bench.png
\`\`\`

The 100-prompt GenEval run scored **0.93125**, with 77 of 80 single-object prompts and 18 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

\`\`\`bash
python3 evaluation/geneval/evaluate.py --model in_context_lora_couple_profile
\`\`\`
