# SDXL-Turbo image-to-image on MLU590

[SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304) edits a photo from a text prompt. The first run downloads the FP16 pipeline from Hugging Face.

## Inference

Example input · [castle.jpg](../../../models/sdxl_turbo_img2img/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/sdxl_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/turbo.png
```

The runner resizes the photo to 512 × 512 and uses the Euler ancestral scheduler. With two requested steps and strength 0.5, the pipeline performs one denoising update. Guidance is 0.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_turbo_img2img
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/sdxl_turbo_img2img/README.md). The normalized Judge scores were **0.578** on MLU590 and **0.586** on A100.

Results go to `outputs/sdxl_turbo_img2img/imgedit50-mlu590/metrics.json`.
