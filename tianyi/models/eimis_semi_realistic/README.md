# EimisSemiRealistic v1.0

Generate a semi-realistic illustration on one NVIDIA A100. The runner downloads the author's Stable Diffusion 1.5 checkpoint and uses its embedded CLIP weights. The author's recipe uses 896 × 768 images, 20 DPM++ 2S a Karras steps and guidance 8. The fixed evaluation uses FP16 and a seeded CPU generator for the initial and ancestral noise. [Model release and recipe](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a)

```bash
bash tianyi/models/eimis_semi_realistic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/eimis_semi_realistic/bench.png
```

The rerun with the author's recipe scored **0.69375** on the 100 GenEval prompts. [GenEval dataset and evaluation procedure](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model eimis_semi_realistic
```
