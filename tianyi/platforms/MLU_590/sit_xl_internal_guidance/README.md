# SiT-XL/2 Internal Guidance on MLU590

SiT-XL/2 produces 256 × 256 ImageNet samples with the published EMA checkpoint
and EMA VAE. It uses 250 Euler–Maruyama steps, CFG 1.35, and internal guidance
1.4. The launcher fetches the pinned author sampler and model weights.
[Author code](https://github.com/CVL-UESTC/Internal-Guidance/tree/d048cc3e132001636dd35114720c4754295d1e52)

Build the shared MLU590 image and generate three labeled samples.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/sit_xl_internal_guidance/run.sh \
    --class-labels 0 10 20 --seed 42 --output-dir /outputs/sit_xl_internal_guidance
```

The evaluation uses the same 100 ImageNet labels, seeds and validation
references as A100. It writes FID and KID to the model's evaluation output.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model sit_xl_internal_guidance
```
