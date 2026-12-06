# Qwen Image Edit 2511 FP8 on MetaX C500

This model uses the 1038lab FP8 checkpoint with the text encoder and VAE from Qwen Image Edit 2511. It resizes the source to 512 × 512 and applies the edit in 40 steps with sequential CPU offload. The launcher downloads both models from fixed Hugging Face revisions. [FP8 checkpoint](https://huggingface.co/1038lab/Qwen-Image-Edit-2511-FP8/tree/f0487a2fd231fbf91b5267650cde228aeb4441b4) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_image_edit_2511_fp8/run.sh \
  --image /assets/input.jpg --prompt "Turn the picture into a clay sculpture" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2511_fp8
```

The accepted C500 run scored **0.608** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
