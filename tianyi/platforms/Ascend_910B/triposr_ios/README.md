# TripoSR-iOS on Ascend 910B

The runner downloads the [ONNX encoder and decoder](https://huggingface.co/jc-builds/triposr-ios) and runs their operators in PyTorch on the NPU.

```bash
bash tianyi/platforms/Ascend_910B/triposr_ios/run.sh --image /workspace/tianyi/models/triposr_ios/mug.png --output /outputs/triposr_ios/mesh.ply
```

Measure Chamfer-L1 on the Google Scanned Objects tableware sample.

```bash
python3 evaluation/gso_triposr_ios/evaluate_ascend910b.py --model triposr_ios
```
