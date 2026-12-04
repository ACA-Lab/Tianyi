# HunyuanImage 2.1 FP8

The A100 run uses the FP8 base and refiner on one GPU. It generates 2048 × 2048 images with 50 base steps, guidance 3.5 and shift 5, with prompt enhancement disabled. The launch script fetches the pinned author implementation directly from Tencent. [Author code and license](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1/tree/307df8801d176740dafb67b2872c831cb9362cf9) · [Weights](https://huggingface.co/tencent/HunyuanImage-2.1/tree/e435da11d9e8795a25e224c5ba27b099ed45c55b) · [Sampling settings](config.json)

```bash
bash tianyi/models/hunyuanimage21/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hunyuanimage.png
python3 evaluation/geneval/evaluate.py --model hunyuanimage21
```

Run `M002018-t2i-08` scored **0.88125** on GenEval100. [Evaluation](../../../evaluation/geneval/README.md)
