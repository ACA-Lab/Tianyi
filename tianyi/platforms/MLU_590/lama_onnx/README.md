# LaMa ONNX on MLU590

LaMa repairs masked regions of a 512×512 RGB image. The runner downloads the [FP32 ONNX graph](https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444) and executes it with PyTorch operators on MLU. Nonzero mask pixels mark the region to repair.

```sh
bash tianyi/platforms/MLU_590/lama_onnx/run.sh \
    --image /outputs/crop.png --mask /outputs/mask.png --output /outputs/repaired.png
```

```sh
python3 evaluation/lama_imgedit/evaluate_MLU590.py --model lama_onnx
```

The evaluation rebuilds the same 50 crops and masks as A100. The ImgEdit Judge receives each original image, edit instruction and reconstructed crop.
