# MeshAnything V2 on MLU590

MeshAnything V2 simplifies a dense triangle mesh. It samples 8,192 points
and normals from the input mesh, then generates new faces with the author's
greedy decoder. Model weights stay in FP32 and the forward pass uses FP16
autocast. [Checkpoint](https://huggingface.co/Yiwen-ntu/MeshAnythingV2/tree/eaa7704d9d0c58456ab415e880e3fb82db9b3c81)

## Inference

Save the source mesh as `outputs/input.obj` in the repository root.

```sh
bash tianyi/platforms/MLU_590/meshanything_v2/run.sh --input /outputs/input.obj --output /outputs/simplified.obj
```

## Evaluation

```sh
python3 evaluation/meshanything_v2_gso/evaluate_MLU590.py --model meshanything_v2
```

The evaluation simplifies one public GSO mesh. It samples 20,000 points per
surface and reports the mean nearest-neighbor distance in both directions
using the same input normalization for the reference and prediction.
[GSO object](https://fuel.gazebosim.org/1.0/GoogleResearch/models/U_By_Kotex_Sleek_Regular_Unscented_Tampons_36_Ct_Box)
