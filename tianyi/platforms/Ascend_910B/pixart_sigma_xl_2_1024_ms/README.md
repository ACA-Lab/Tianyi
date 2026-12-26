# PixArt-Sigma XL/2 1024 MS on Ascend 910B

Generate a 512 × 512 image in 50 steps. The runner downloads the [weights](<https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/pixart_sigma_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_xl_2_1024_ms/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixart_sigma_xl_2_1024_ms
```
