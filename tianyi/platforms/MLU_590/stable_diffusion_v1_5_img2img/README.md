# Stable Diffusion 1.5 image-to-image on MLU590

Stable Diffusion 1.5 edits a source image using a text prompt. The first run downloads the [EMA-only checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and CLIP files from ModelScope, and the [pipeline configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) from Hugging Face.

## Inference

Save a photo as `outputs/photo.jpg` and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/stable_diffusion_v1_5_img2img/run.sh \
    --image /outputs/photo.jpg --prompt 'Make it a watercolor' \
    --seed 42 --output /outputs/sd15.png
```

The [shared pipeline](../../../models/stable_diffusion_v1_5_img2img/infer.py) resizes the input to 512 × 512 and runs in FP16. Both platforms use PNDM with 20 configured steps, strength 0.75 and guidance 7.5. Each device generates its own noise from the supplied seed.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model stable_diffusion_v1_5_img2img
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with seeds 42–91. The normalized Judge scores were **0.482** on MLU590 and **0.464** on A100. Results go to `outputs/stable_diffusion_v1_5_img2img/imgedit50-mlu590/metrics.json`.
