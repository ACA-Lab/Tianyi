# TripoSR-iOS ONNX

Run the published iOS ONNX encoder and decoder on one A100. The launcher fetches both graphs and their external tensors from Hugging Face. The Python mesh extractor uses the archived 64³ density grid and its 75th-percentile threshold. [Model card](https://huggingface.co/jc-builds/triposr-ios) · [GSO evaluation](../../../evaluation/gso_triposr_ios/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-triposr-ios python -m tianyi.models.triposr_ios.infer --image /workspace/tianyi/models/triposr_ios/mug.png --output /outputs/mesh.ply
```
