# StableDelight on MLU590

[StableDelight](https://huggingface.co/Stable-X/yoso-delight-v0-4-base) estimates
the diffuse colors of an image by removing illumination. It downloads the
pinned FP16 checkpoint from Hugging Face, samples once at processing resolution
2048, and returns the input image size.

Build the shared image from the repository root.

Example input · [warm-studio.jpg](../../../models/yoso_delight/warm-studio.jpg)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/yoso_delight/run.sh \
  --image /workspace/tianyi/models/yoso_delight/warm-studio.jpg --seed 42 \
  --output /outputs/delighted.png
```

The ImgEdit evaluator scores 50 outputs from the same inputs as A100.
StableDelight estimates illumination removal for every image.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model yoso_delight
```
