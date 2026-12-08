# LaMa ONNX on MetaX C500

LaMa repairs a masked region in a 512×512 image. The launcher downloads the FP32 model from [Hugging Face](https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444).

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and put the crop and mask in the same input directory.

```sh
export TIANYI_ASSET_DIR=/path/to/inputs
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/lama_onnx/run.sh \
  --image /assets/crop.png --mask /assets/mask.png --output /outputs/repaired.png
```

## Evaluation

```sh
python3 -m evaluation.lama_imgedit.evaluate_MUXIC500 --model lama_onnx
```

The evaluation uses 50 fixed masks and crops from ImgEdit. The archived C500 score was **0.450**. [LaMa evaluation](../../../../evaluation/lama_imgedit/README.md)
