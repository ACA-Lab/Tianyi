# DDPM Iris 256 on MLU590

[DDPM Iris 256](https://huggingface.co/nakajimayoshi/ddpm-iris-256) is an unconditional diffusion model for 256 × 256 RGB microscopy images. The MLU590 runner uses the original checkpoint and 1,000 DDPM steps in FP32.

## Inference

The command downloads the checkpoint from Hugging Face and writes one image to `outputs/iris/0000.png`. Use `--count` to generate more images.

```sh
bash tianyi/platforms/MLU_590/ddpm_iris_256/run.sh \
  --seed 42 --output-dir /outputs/iris
```

## Evaluation

The evaluator generates 100 samples and downloads the public TIFFs for the 100 IDR0160 reference crops. Clean-FID extracts Inception features on CPU and writes KID and FID to `outputs/ddpm_iris_256/idr0160-mlu590/metrics.json`. The archived MLU590 KID was **0.185588**.

```sh
python3 evaluation/idr0160/evaluate_MLU590.py --model ddpm_iris_256
```
