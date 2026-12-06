# HighRiseMixV2

HighRiseMixV2 is a Stable Diffusion 1.5 text-to-image checkpoint. The A100 run uses float16, 512 × 512 images, 20 denoising steps and a guidance scale of 7.5. Model revisions and generation settings are in [config.json](config.json). [Model card](https://huggingface.co/0RisingStar0/HighRiseMixV2)

```bash
bash tianyi/models/highrise_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/highrise_mix/bench.png
```

Run from the repository root. The launcher builds the A100 inference image on first use. The checkpoint, CLIP text encoder, tokenizer and Stable Diffusion configuration are downloaded from Hugging Face and cached across runs.

The November 7 direct run scored **0.68125** on 100 newly generated images. Its scheduler was identified as DDIM by reloading the archived pipeline. The earlier run `M000001-t2i-16` recorded PNDM and scored **0.70** on its own 100 images. To reproduce the direct evaluation, run `python3 evaluation/geneval/evaluate.py --model highrise_mix`. [Evaluation script](../../../evaluation/geneval/evaluate.py)
