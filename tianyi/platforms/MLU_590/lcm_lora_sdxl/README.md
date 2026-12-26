# SDXL LCM-LoRA on MLU590

[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdxl) lets
[SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
edit an image in four steps. The input is resized to 1024 × 1024 with
Lanczos. The MLU merges the LoRA in FP16 and runs with strength 0.6 and
guidance 1.0.

## Inference

Use the [MLU590 image](../../../../dockerfiles/README.md) from the repository
root. The first run downloads the base and LoRA. For a new cache, run
`python3 -m scripts.build_mlu590_sincos` once on an A100 and copy
`$HF_HOME/tianyi/a100-sincos` to the same location on the MLU host.
These tables keep the VAE and sampler noise aligned with the A100.

Example input · [castle.jpg](../../../models/lcm_lora_sdxl/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/lcm_lora_sdxl/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) downloads the benchmark
and runs 50 edits with seeds 42–91. The judge scores the edits on the MLU.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_sdxl
```
