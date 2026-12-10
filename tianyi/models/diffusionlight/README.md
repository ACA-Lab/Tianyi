# DiffusionLight

The archived A100 route uses the FP16 SDXL inpainting model with depth ControlNet and the released DiffusionLight LoRA. The author generates EV 0, −2.5 and −5 with 30 denoising steps and two iterations of 30 candidates for each exposure. The infer and evaluation entry points write the EV 0 image used by the Judge.

Example input · [scene.jpg](scene.jpg)

```bash
bash tianyi/models/diffusionlight/run.sh --image /workspace/tianyi/models/diffusionlight/scene.jpg \
    --prompt "a perfect mirrored reflective chrome ball sphere" \
    --output /outputs/light_probe.png
python3 -m evaluation.diffusionlight_polyhaven.evaluate --model diffusionlight
```

The 50 inputs are tone-mapped perspective crops of CC0 Poly Haven panoramas. The archived ImgEdit Judge score was **0.848** (4.24 ÷ 5). [HDR sources and credits](../../../evaluation/diffusionlight_polyhaven/photos.json) · [Author code](https://github.com/DiffusionLight/DiffusionLight/tree/7130ec43739d6c9fe1e70cf5f0389b8f72f5ddbc) · [Checkpoint](https://huggingface.co/DiffusionLight/DiffusionLight/tree/bda34823e932601b3eb9aff0276f00925cdeea46)
