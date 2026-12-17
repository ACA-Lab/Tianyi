# Waifu Diffusion JiT on MLU590

[Waifu Diffusion JiT](https://huggingface.co/ruwwww/waifu_diffusion) generates 80 × 80 anime faces from random noise. The runner uses the [author’s notebook](https://github.com/ruwwww/waifu_diffusion/blob/8c7f8435091b08fe87f6a7609ea3960dc50fe8f0/notebook.ipynb) and downloads the checkpoint from Hugging Face. It runs 50 Euler steps in FP32 on MLU590 and converts the Lab output to RGB.

## Inference

Run from the repository root with the shared MLU590 image. Each image uses the next seed, starting at 42.

```bash
bash tianyi/platforms/MLU_590/ruwwww_waifu_diffusion/run.sh --seed 42 --count 4 --output-dir /outputs/waifu
```

The PNG files appear in `outputs/waifu/`, starting with `0000.png`.

## Evaluation

```bash
python3 evaluation/anigan_test/evaluate_MLU590.py --model ruwwww_waifu_diffusion
```

The evaluator generates 100 faces with seeds 42–141 and downloads the same 100 AniGAN testA references used on A100. Inception V3 extracts features on MLU590. The primary metric is FID. The evaluator also reports KID and its standard deviation in `outputs/ruwwww_waifu_diffusion/anigan-test-mlu590/metrics.json`.
