# Qwen Image Edit 2511 on MetaX C500

Qwen Image Edit 2511 applies a text instruction to a reference image. The launcher uses the original BF16 model with 40 denoising steps and chooses the output size from the input image. It downloads the pinned weights from Hugging Face. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card. Put `input.jpg` in your input directory.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_image_edit_2511/run.sh \
  --image /assets/input.jpg --prompt "Change the coat to dark green" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2511
```

The accepted C500 run scored **0.778** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
