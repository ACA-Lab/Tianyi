# Dreamer SDXL ControlNet Inpaint on MetaX C500

Dreamer edits an image from a text instruction. The original RGB image goes
directly to ControlNet. The [A100 settings](../../../models/dreamer_sdxl_controlnet_inpaint/config.json)
use 30 Euler steps, guidance 7.5 and ControlNet scale 1.0. The output is
768 × 1280 pixels.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the FP16 [ControlNet v2][control] and
[SDXL base][base] weights from Hugging Face on the first run.

Example input · [castle.jpg](../../../models/dreamer_sdxl_controlnet_inpaint/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dreamer_sdxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/dreamer_sdxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/dreamer_sdxl_controlnet_inpaint/edit.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on the
same 50 images and instructions as A100, with seeds 42–91. ImgEdit Judge
scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamer_sdxl_controlnet_inpaint
```

The same C500 Judge scored the C500 edits **0.496** and the A100 edits
**0.520**, a relative difference of 4.62%.

[control]: https://huggingface.co/destitech/controlnet-inpaint-dreamer-sdxl/tree/e37388101f7f551a0ed5a621c0d7da434f0e0124/v2
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b
