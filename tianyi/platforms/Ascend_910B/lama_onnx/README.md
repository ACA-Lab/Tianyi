# LaMa ONNX on Ascend 910B

The [FP32 model](https://huggingface.co/Carve/LaMa-ONNX) repairs nonzero mask pixels in a 512 × 512 image. Evaluation uses the [50 fixed ImgEdit crops and masks](../../../../evaluation/lama_imgedit/).

```bash
bash tianyi/platforms/Ascend_910B/lama_onnx/run.sh --image /workspace/tianyi/models/lama_onnx/crop.png --mask /workspace/tianyi/models/lama_onnx/mask.png --output /outputs/repaired.png
python3 -m evaluation.lama_imgedit.evaluate_ascend910b --model lama_onnx
```
