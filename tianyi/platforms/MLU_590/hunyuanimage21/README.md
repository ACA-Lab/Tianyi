# HunyuanImage 2.1 FP8 on MLU590

HunyuanImage 2.1 generates 2048 × 2048 images from text with an FP8 base model and a four-step refiner. It shares the A100 weights and sampling settings, including 50 base steps, guidance 3.5, shift 5 and disabled prompt enhancement. Both stages run on one 80 GiB MLU590. The text encoders move to host memory after use so the refiner fits on the same card. The first run downloads the weights and text encoders from Hugging Face and ModelScope. [Author code](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1/tree/307df8801d176740dafb67b2872c831cb9362cf9) · [Model and sampling settings](../../../models/hunyuanimage21/config.json)

```bash
bash tianyi/platforms/MLU_590/hunyuanimage21/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hunyuanimage.png
```

The GenEval command generates the shared 100-prompt set on MLU590 and scores the images on CPU. MLU590 scored **0.88750** and A100 scored **0.88125**. [GenEval](../../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hunyuanimage21
```
