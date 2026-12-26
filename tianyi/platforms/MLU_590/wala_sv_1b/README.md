# WaLa-SV-1B on MLU590

[WaLa-SV-1B](https://huggingface.co/ADSKAILab/WaLa-SV-1B) predicts a 3D shape from one RGB image using wavelet diffusion and exports an OBJ mesh. The first run downloads the checkpoint from Hugging Face and DINOv2 from Meta. The Autodesk Non-Commercial License (3D Generative) v1.0 applies.

## Inference

The single-image defaults match A100 with 100 steps, guidance 3 and seed 42.

Example input · [mug.png](../../../models/wala_sv_1b/mug.png)

```bash
bash tianyi/platforms/MLU_590/wala_sv_1b/run.sh \
  --image /workspace/tianyi/models/wala_sv_1b/mug.png --output /outputs/mesh.obj
```

## Evaluation

```bash
python3 evaluation/gso_wala/evaluate_MLU590.py --model wala_sv_1b
```

The [GSO evaluation](../../../../evaluation/gso_wala/README.md) downloads five object views and their reference meshes. Both platforms use 5 steps and guidance 1.8, resetting the seed to 42 for each object. The scorer samples 20,000 points per mesh and aligns the surfaces with rigid ICP. Mean Chamfer-L1 was 0.041485 on MLU590 and 0.041608 on A100.
