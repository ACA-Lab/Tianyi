# FaceGen v1 on MLU590

[FaceGen v1](https://huggingface.co/LH-Tech-AI/FaceGen-v1) is a DCGAN that generates
128 × 128 RGB portraits from 128-dimensional Gaussian noise. The shared inference
code downloads the generator checkpoint from Hugging Face.

From the repository root, build the shared MLU590 image if it is absent, then
generate one image with seed 42. The image is saved to
`outputs/facegen_v1/0000.png`.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/facegen_v1/run.sh
```

Run the same Clean-FID protocol as A100. It generates 100 images with seeds 42–141
and downloads the 96 2025 Wikimedia Commons reference crops. FID and KID are
written to `outputs/facegen_v1/clean_fid_mlu590/metrics.json`.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model facegen_v1
```
