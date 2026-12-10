# WaLa-SV-1B

Generate a wavelet-based 3D mesh from one RGB image on one A100. The launcher downloads the Autodesk checkpoint from Hugging Face and the DINOv2 weights from Meta. WaLa is provided under the Autodesk Non-Commercial License (3D Generative) v1.0. [Model card](https://huggingface.co/ADSKAILab/WaLa-SV-1B) · [Evaluation](../../../evaluation/gso_wala/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-wala python -m tianyi.models.wala_sv_1b.infer --image /workspace/tianyi/models/wala_sv_1b/mug.png --output /outputs/mesh.obj
```
