# LaMa ONNX

Run on one NVIDIA A100 with a 512×512 RGB image and a same-size mask. Nonzero mask pixels are repaired. The launcher downloads the FP32 checkpoint from Hugging Face.

Example inputs · [crop.png](crop.png) · [mask.png](mask.png)

```bash
tianyi/models/lama_onnx/run.sh --image /workspace/tianyi/models/lama_onnx/crop.png --mask /workspace/tianyi/models/lama_onnx/mask.png --output /outputs/repaired.png
python3 -m evaluation.lama_imgedit.evaluate --model lama_onnx
```

The evaluation reconstructs the frozen crops and masks for all 50 ImgEdit samples. LaMa receives the crops and masks; the Judge receives the original images and instructions. The archived score is 2.31 out of 5 (0.462 normalized). This measures the masked reconstructions under the ImgEdit Judge, not LaMa's ability to follow text instructions.
