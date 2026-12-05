# Luma IMM

Run the ImageNet-256 class-conditioned model on one A100 with CUDA 12.4. It uses the author's eight-step sampler, the identity time embedding and CFG 1.5. The checkpoint and VAE download automatically from Hugging Face. [Model release](https://huggingface.co/lumaai/imm)

```bash
tianyi/models/luma_imm/run.sh --class-id 6 --seed 42 --output outputs/imm.png
```

```bash
scripts/run_a100.sh a100-cu124-imm python -m evaluation.imm_imagenetv2.evaluate \
  --output-dir outputs/imm_eval
```

The evaluation uses one ImageNetV2 matched-frequency reference per sampled class and generates 100 images with matching class labels. The archived estimates were KID 0.003622068 and FID 163.541535569 for this subset.
