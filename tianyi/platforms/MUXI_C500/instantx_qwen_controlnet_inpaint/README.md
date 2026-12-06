# InstantX Qwen Image ControlNet Inpainting on MetaX C500

InstantX applies text-directed edits with a Qwen Image ControlNet. The ImgEdit runner resizes the RGB input to 512 × 512 and uses a white mask to make the whole frame editable. Both platforms use BF16, 30 steps, true CFG 4 and a ControlNet scale of 1. The first run downloads the pinned [Qwen Image model](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [inpainting ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting/tree/5387c47add7b3a9b1d6341b75a251d235408c670).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/instantx_qwen_controlnet_inpaint/run.sh \
  --image /assets/input.jpg --prompt "Change the car to a yellow taxi" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model instantx_qwen_controlnet_inpaint
```

The original Judge scored the 50 C500 edits **0.488**, against **0.502** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
