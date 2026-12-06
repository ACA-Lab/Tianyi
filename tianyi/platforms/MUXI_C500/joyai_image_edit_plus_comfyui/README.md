# JoyAI Image Edit Plus on MetaX C500

JoyAI Image Edit Plus edits one reference image from a text instruction. The original ComfyUI workflow uses the BF16 UNet, Qwen3-VL text encoder and Wan 2.1 VAE. It samples at 1024 × 1024 with 30 Euler steps, the normal scheduler, CFG 4 and an empty negative instruction. The runner downloads the pinned weights from Hugging Face on first use. [Model weights](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-ComfyUI/tree/d99f015974e9e5c720288e0c3c48343e71ebc036)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/joyai_image_edit_plus_comfyui/run.sh \
  --image /assets/input.jpg --prompt "Turn the photograph into a pencil drawing" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The original ImgEdit Judge scored the 50 C500 outputs **0.730** and the A100 outputs **0.734**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model joyai_image_edit_plus_comfyui
```
