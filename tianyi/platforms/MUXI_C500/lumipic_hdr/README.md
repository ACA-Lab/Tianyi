# LumiPic HDR on MetaX C500

[LumiPic](https://github.com/oumad/LumiPic) converts a photo to scene-linear
HDR. The first run downloads the [step-1750 LoRA](https://huggingface.co/oumoumad/LumiPic)
and [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B).
Inference uses BF16, 25 steps and guidance 3 at the input aspect ratio.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the [shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`. Keep the HDR instruction unchanged.

Example input · [castle.jpg](../../../models/lumipic_hdr/castle.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/lumipic_hdr/run.sh \
  --image /workspace/tianyi/models/lumipic_hdr/castle.jpg \
  --prompt 'Convert this image to HDR' \
  --seed 42 --output /outputs/hdr.png
```

The author’s LogC3 decoder produces `hdr.exr` in half precision. The PNG
preview uses Reinhard tonemapping. C500 groups image tokens in blocks of
128 and computes normalization in the BF16 decoder by channel group.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [ImgEdit](../../../../evaluation/imgedit/README.md)
scores the 50 PNG previews with the adjustment rubric and seeds 42–91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lumipic_hdr
```
