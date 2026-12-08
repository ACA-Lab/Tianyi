# MAR-Base on MLU590

MAR-Base generates 256 × 256 ImageNet images with 64 masked autoregressive
iterations and 100 inner diffusion steps. It uses CFG 4, FP16 autocast, and the
KL-16 decoder. The launcher downloads the pinned sampler and both checkpoints
from Hugging Face. [MAR release](https://huggingface.co/jadechoghari/mar/tree/a89a6d383f64d686dd08f5438a706ef48fe44540)

Build the shared MLU590 image and generate one image for class 207.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/mar_base/run.sh \
    --class-labels 207 --seed 42 --output-dir /outputs/mar_base
```

The evaluation generates one sample per class for the same 100 classes used on
A100. It downloads the pinned ImageNet references and reports Clean-FID and KID.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model mar_base
```
