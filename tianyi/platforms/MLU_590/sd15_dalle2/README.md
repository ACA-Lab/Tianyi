# SD 1.5 DALLE-2 on MLU590

[SD 1.5 DALLE-2](https://huggingface.co/snwy/SD1.5-DALLE-2/tree/c23b1a1143e33a4cffbaa0f904342f829ffce29a) is a Stable Diffusion 1.5 text-to-image checkpoint from snwy. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline uses FP16 on MLU590 and decodes images in FP32.

```bash
bash tianyi/platforms/MLU_590/sd15_dalle2/run.sh \
    --prompt 'a photo of a red canoe on a lake' --seed 42 --output /outputs/sd15_dalle2/sample.png
```

## GenEval

The [settings](../../../models/sd15_dalle2/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.69375** on MLU590 and **0.69375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd15_dalle2
```
