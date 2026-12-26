# LaMa ONNX on MetaX C500

LaMa repairs a masked region in a 512×512 image. The launcher downloads the FP32 model from [Hugging Face](https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444).

## Inference

Follow the [C500 setup](../README.md#setup).

Example inputs · [crop.png](../../../models/lama_onnx/crop.png) · [mask.png](../../../models/lama_onnx/mask.png)

```sh
bash tianyi/platforms/MUXI_C500/lama_onnx/run.sh \
  --image /workspace/tianyi/models/lama_onnx/crop.png \
  --mask /workspace/tianyi/models/lama_onnx/mask.png --output /outputs/repaired.png
```

## Evaluation

```sh
python3 -m evaluation.lama_imgedit.evaluate_MUXIC500 --model lama_onnx
```

The evaluation uses 50 fixed masks and crops from ImgEdit. The archived C500 score was **0.450**. [LaMa evaluation](../../../../evaluation/lama_imgedit/README.md)
