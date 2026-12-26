# ControlNet 1.1 InstructPix2Pix on MetaX C500

ControlNet InstructPix2Pix edits a photo from a text instruction. It uses the
full RGB image as the control signal. The [shared SD 1.5 pipeline](../../../models/controlnet_sd15_instructpix2pix/README.md)
resizes the image to 512 × 512 and runs in FP16 with CPU offload.

## Inference

Use the shared [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node. The first run
fetches [ControlNet][control] and the [pipeline configuration][config] from
Hugging Face and the [SD 1.5 EMA checkpoint][base] from ModelScope.

Example input · [castle.jpg](../../../models/controlnet_sd15_instructpix2pix/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_instructpix2pix/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_instructpix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/controlnet_sd15_instructpix2pix/edit.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses the
same 50 images and instructions as A100, with CPU seeds 42–91. Each edit
uses 30 UniPC steps, guidance 7.5 and ControlNet scale 1.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_instructpix2pix
```

[control]: https://huggingface.co/lllyasviel/control_v11e_sd15_ip2p/tree/1fed6ebb905c61929a60514830eb05b039969d6d
[config]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14
[base]: https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318
