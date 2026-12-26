# PixArt-Sigma 900M on Ascend 910B

Generate a 1024 × 1024 image in 20 steps. The runner downloads the [weights](<https://huggingface.co/dataautogpt3/PixArt-Sigma-900M>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/pixart_sigma_900m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_900m/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixart_sigma_900m
```
