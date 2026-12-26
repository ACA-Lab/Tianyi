# Hunyuan3D-1 Standard on MLU590

[Hunyuan3D-1](https://huggingface.co/tencent/Hunyuan3D-1) reconstructs a
3D object from one image. U2NET removes the background. The standard
multiview model generates six views in 50 steps with guidance 2, then
SVRM reconstructs a mesh with vertex colors. Both models run in FP16.

## Inference

The first run fetches the pinned
checkpoint from Hugging Face and U2NET from the rembg release. Use the
shared `$HF_HOME/tianyi/a100-sincos` cache for multiview noise. On a new
installation, run `python3 -m scripts.build_mlu590_sincos` once on an A100
with CUDA 12.4 and copy the resulting directory to the MLU host.

Example input · [mug.png](../../../models/hunyuan3d_1/mug.png)

```bash
bash tianyi/platforms/MLU_590/hunyuan3d_1/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_1/mug.png --output-dir /outputs/hunyuan3d1 \
  --seed 42
```

Open `outputs/hunyuan3d1/mesh_vertex_colors.obj` to inspect the mesh.
The image includes Tencent's license and notice.

## Evaluation

```bash
python3 evaluation/gso_hunyuan3d_1/evaluate_MLU590.py --model hunyuan3d_1
```

The [GSO evaluation](../../../../evaluation/gso_hunyuan3d_1) takes the first
ten objects with verified reference transforms. It keeps the original
fixture positions for seeds 42–49, 51 and 52. The score is the mean
Chamfer-L1 after rigid alignment of 20,000 points per surface.
