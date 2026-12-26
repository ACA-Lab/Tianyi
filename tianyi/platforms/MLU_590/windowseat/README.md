# WindowSeat on MLU590

WindowSeat removes reflections from a single photo. It loads the author's
LoRA and text embeddings on the BF16 Qwen-Image-Edit-2509 base. Two MLU590 cards
share the transformer. The launcher uses the author's 768-pixel tiling and
seed 42. [Author source](https://github.com/huawei-bayerlab/windowseat-reflection-removal/tree/e5ccbebd583ba53f385092ff5cb02898f1645709) · [Weights](https://huggingface.co/huawei-bayerlab/windowseat-reflection-removal-v1-0/tree/c1f59ca02bff68535c976e5e17147b3d9323309e)

## Inference

Choose two cards with
`MLU_CARD` and `MLU_CARD2`.

Example input · [reflections](../../../models/windowseat/reflections/)

```sh
MLU_CARD=0 MLU_CARD2=1 bash tianyi/platforms/MLU_590/windowseat/run.sh \
  --input /workspace/tianyi/models/windowseat/reflections --output /outputs/restored
```

## Evaluation

```sh
python3 evaluation/windowseat/evaluate_MLU590.py --model windowseat
```

The evaluator downloads Nature20, Real20 and SIR2-500 from their published
sources. It writes predictions, PSNR, SSIM, MS-SSIM and LPIPS under
`outputs/windowseat-mlu590/`. The headline score is weighted SIR2-500 PSNR.
