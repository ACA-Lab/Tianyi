# 3D Render Style XL on MLU590

[3D Render Style XL](https://huggingface.co/goofyai/3d_render_style_xl/tree/5ec74a57db5e244a2157173781a7b29045f88237) gives SDXL images the look of a 3D render. The launcher downloads SDXL Base 1.0 from ModelScope and the LoRA from Hugging Face. It uses the [A100 configuration](../../../models/goofyai_3d_render_style_xl/config.json) with the default LoRA scale.

## Inference

Both CLIP encoders run on CPU. The UNet and VAE run on MLU590. If the shared cache is empty, build the rounding tables once on an A100 with PyTorch 2.6.0+cu124. Make `a100-ernie/{exp2,rsqrt}.bin` and `a100-fp16/gelu.bin` available under `$HF_HOME/tianyi` on the MLU host.

```sh
python3 -m tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

Run from the repository root on the MLU host. The model generates a 512 × 512 image in FP16 with 50 Euler steps, guidance 7.5 and a CPU noise generator.

```sh
bash tianyi/platforms/MLU_590/goofyai_3d_render_style_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/goofyai_3d_render_style_xl/bench.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model goofyai_3d_render_style_xl
```

[GenEval](../../../../evaluation/geneval) generates 100 images with seeds 42–141. The CPU evaluator gives equal weight to the 80 single-object prompts and the 20 two-object prompts.
