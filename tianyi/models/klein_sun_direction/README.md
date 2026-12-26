# FLUX.2 Klein 9B Sun Direction

The ComfyUI graph receives the scene, the author’s directional lighting sphere and an editing instruction. It uses the distilled FLUX.2 Klein 9B diffusion model, Qwen 3 8B text encoder, FLUX.2 VAE and the author’s LoRA at strength 1. Sampling uses four Euler steps with CFG 1 and the native Flux2 scheduler. The source scene passes through Lanczos scaling to one megapixel. Access to the gated base requires accepting its Hugging Face terms. [Adapter and original workflow](https://huggingface.co/eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B/tree/d9e7e4e2e82094b17155f5654ac3330f91ae449a) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

Example inputs · [castle.jpg](castle.jpg) · [light-sphere.png](light-sphere.png)

```sh
bash tianyi/models/klein_sun_direction/run.sh \
  --image /workspace/tianyi/models/klein_sun_direction/castle.jpg \
          /workspace/tianyi/models/klein_sun_direction/light-sphere.png \
  --prompt 'Match the lighting direction shown on the sphere.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.polyhaven_sun.evaluate --model klein_sun_direction
```

Run `M000590-edit-05` scored all 50 edits on one A100-SXM4-40GB. The mean was **1.02/5 (0.204)** and all 50 Judge replies followed the dimension-order instruction. [Source panoramas, lighting sphere and rubric](../../../evaluation/polyhaven_sun/README.md)
