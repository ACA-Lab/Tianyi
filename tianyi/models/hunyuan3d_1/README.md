# Hunyuan3D-1 Standard

Reconstruct a vertex-colored OBJ from one image on an A100. U2NET removes the background on CPU, the standard model generates six views, and SVRM reconstructs the mesh. Model weights are downloaded from Hugging Face and the U2NET release. [Model card](https://huggingface.co/tencent/Hunyuan3D-1) · [GSO evaluation](../../../evaluation/gso_hunyuan3d_1/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-hunyuan3d1 python -m tianyi.models.hunyuan3d_1.infer --image /workspace/tianyi/models/hunyuan3d_1/mug.png --output-dir /outputs/hunyuan3d1
```

Tencent Hunyuan is provided under the Tencent Hunyuan Non-Commercial License Agreement. The image includes the upstream agreement and Notice.
