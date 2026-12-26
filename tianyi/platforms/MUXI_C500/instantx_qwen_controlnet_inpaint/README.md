# InstantX Qwen Image ControlNet Inpainting on MetaX C500

InstantX applies text-directed edits with a Qwen Image ControlNet. The ImgEdit runner resizes the RGB input to 512 × 512 and uses a white mask to make the whole frame editable. Both platforms use BF16, 30 steps, true CFG 4 and a ControlNet scale of 1. The first run downloads the pinned [Qwen Image model](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [inpainting ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting/tree/5387c47add7b3a9b1d6341b75a251d235408c670).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/instantx_qwen_controlnet_inpaint/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/instantx_qwen_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/instantx_qwen_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instantx_qwen_controlnet_inpaint --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instantx_qwen_controlnet_inpaint --phase generate
```

Share or copy `outputs/instantx_qwen_controlnet_inpaint/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instantx_qwen_controlnet_inpaint --phase score --a100-judge
```

The original Judge scored the 50 C500 edits **0.488**, against **0.502** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
