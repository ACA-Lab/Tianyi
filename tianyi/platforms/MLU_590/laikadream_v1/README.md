# LaikaDream v1 on MLU590

[LaikaDream v1](https://huggingface.co/laikastudio/laikadream-v1) is a GAN that
generates 128 × 128 dog images from 100-dimensional Gaussian noise. The shared
image includes the author’s generator definition. Inference downloads the
checkpoint from Hugging Face.

From the repository root, build the shared image and generate one image
with seed 42. The example writes `outputs/laikadream_v1/0000.png`.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/laikadream_v1/run.sh
```

The evaluation generates 100 images from seeds 42–141 and downloads the
35 Wikimedia Commons dog photos. It checks each 256 × 256 crop from the
[same thumbnails as A100](../../../../evaluation/clean_fid/commons_dogs.jsonl). Clean-FID
writes FID and KID to
`outputs/laikadream_v1/clean_fid_mlu590/metrics.json`.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model laikadream_v1
```
