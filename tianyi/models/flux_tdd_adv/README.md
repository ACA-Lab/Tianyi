# FLUX TDD-ADV

The A100 run uses FLUX.1-dev in BF16 with model CPU offload and generates 1024 × 1024 images in 8 steps at guidance scale 2.0. The TDD adapter is fused at scale 0.125. [Published adapter](https://modelscope.cn/models/RED-AIGC/TDD/tree/2d29d2bde688ee1fad4800d1c06d0d226056907b) · [Inference settings](config.json)

\`\`\`bash
bash tianyi/models/flux_tdd_adv/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_tdd_adv/bench.png
\`\`\`

The 100-prompt GenEval run scored **0.8375**, with 74 of 80 single-object prompts and 15 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

\`\`\`bash
python3 evaluation/geneval/evaluate.py --model flux_tdd_adv
\`\`\`
