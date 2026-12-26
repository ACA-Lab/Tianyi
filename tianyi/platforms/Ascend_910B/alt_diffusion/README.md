# AltDiffusion on Ascend 910B

Generate a 512 × 512 image in 50 steps. The runner downloads the [weights](<https://huggingface.co/BAAI/AltDiffusion>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/alt_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/alt_diffusion/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model alt_diffusion
```
