# FLUX.2 Klein 4B 360° ERP Outpaint on MetaX C500

This LoRA extends a pinhole image into a seamless 360° equirectangular
panorama. Inference projects the reference onto the author's green canvas
and fills the missing area. Both platforms use the BF16 Klein Base 4B
checkpoint, LoRA strength 0.9, 20 steps and guidance 5 at 2048 × 1024.
[Base weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d) · [LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora/tree/124129f3ebce357c007ffca177d19567246f8bff) · [Projection source](https://github.com/nomadoor/ComfyUI-Panorama-Stickers/tree/732146a0f1dcbafe9ce331401e4465d95e42abe1)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` and place the reference in `outputs/`.

```bash
tianyi/platforms/MUXI_C500/klein_360_erp_outpaint/run.sh \
  --image /outputs/reference.jpg --prompt 'Keep the afternoon lighting and landscape' \
  --seed 42 --output /outputs/panorama.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) uses fifty
source images, the frozen edit instructions and seeds 42–91.
