# UP2You

Reconstruct a clothed human mesh from a directory of reference images on one CUDA 12.4 A100. The [UP2You checkpoint](https://huggingface.co/Co2y/UP2You) and segmentation/diffusion weights download from Hugging Face. DINOv2 downloads its pretrained weights from Meta. The author pipeline saves the reconstructed mesh as `meshes/result_clr.obj`.

Example input · [person-views](person-views/)

```bash
tianyi/models/up2you/run.sh --input-dir /workspace/tianyi/models/up2you/person-views --output-dir /outputs/up2you
```

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.rocketbox_up2you.evaluate
```

The evaluation renders nine 512 × 512 orthographic views for each of eight fixed [Rocketbox avatars](https://huggingface.co/datasets/codepawl/rocketbox-avatars-glb). The archived run used four A100s, with each reconstruction running on one GPU. The scorer scales each mesh to 1.70 m, samples 10,000 surface points per mesh, fits rigid ICP from four starting angles and reports the lowest symmetric squared Chamfer distance. The archived mean was **0.0007566738498203215 m²**. This synthetic proxy uses reference geometry for alignment. Use `--score-only` to evaluate saved meshes.

Rocketbox avatars © 2020 Microsoft, [MIT License](https://github.com/microsoft/Microsoft-Rocketbox/blob/master/LICENSE.md).
