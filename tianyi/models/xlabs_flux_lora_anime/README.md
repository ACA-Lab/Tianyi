# XLabs FLUX Anime LoRA

The A100 run uses FLUX.1-dev in BF16 with model CPU offload and generates 512 × 512 images in 20 steps at guidance scale 3.5. [Published adapter](https://huggingface.co/XLabs-AI/flux-lora-collection/tree/9ddb42ad970b5d31f50ac02d223adea81413ba4c) · [Inference settings](config.json)

\`\`\`bash
bash tianyi/models/xlabs_flux_lora_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_lora_anime/bench.png
\`\`\`

The 100-prompt GenEval run scored **0.91875**, with 79 of 80 single-object prompts and 17 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

\`\`\`bash
python3 evaluation/geneval/evaluate.py --model xlabs_flux_lora_anime
\`\`\`
