# UP2You on MLU590

[UP2You](https://github.com/zcai0612/UP2You) reconstructs a colored 3D mesh of a person from several photos. It generates six RGB views and six normal maps, then fits the mesh to those views.

## Inference

Put the photos of one person in `outputs/photos/` and run from the repository root with the shared MLU590 image.

```bash
tianyi/platforms/MLU_590/up2you/run.sh --input-dir /outputs/photos --output-dir /outputs/up2you
```

The first run downloads [UP2You](https://huggingface.co/Co2y/UP2You), [Stable Diffusion 2.1](https://huggingface.co/Manojb/stable-diffusion-2-1-base) and [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) from Hugging Face, plus DINOv2 weights from Meta. The colored mesh is saved to `outputs/up2you/meshes/result_clr.obj`.

Both diffusion stages use FP16, 50 steps, guidance 3 and seed 42. During the 700 mesh updates, the CPU renders normals and alpha while the MLU computes the loss and updates the mesh.

## Evaluation

```bash
python3 evaluation/rocketbox_up2you/evaluate_MLU590.py --model up2you
```

The evaluator downloads eight [Rocketbox avatars](https://huggingface.co/datasets/codepawl/rocketbox-avatars-glb) and renders nine views per avatar. Set `MLU_CARDS=0,1` to split the avatars across two cards. Each reconstruction uses one card.

The CPU scorer shared with A100 samples 10,000 points per mesh and tries four ICP starting angles. This proxy measures mean symmetric squared Chamfer distance in m². Lower is better. Results go to `outputs/rocketbox_up2you_mlu590/metrics.json`. Use `--score-only` to rescore saved meshes.

Rocketbox avatars © 2020 Microsoft, [MIT License](https://github.com/microsoft/Microsoft-Rocketbox/blob/master/LICENSE.md).
