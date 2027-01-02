# ManiFold on MLU590

[ManiFold](https://huggingface.co/SVECTOR-CORPORATION/ManiFold) reconstructs
a 3D mesh from an RGBA image. The alpha channel separates the object from
the background. The sparse structure and latent samplers each run for eight
steps. Both use FlashAttention on MLU590.

## Inference

Accept the model terms on Hugging Face and set `HF_TOKEN` for an account with
access. The first run downloads the ManiFold checkpoint and Meta's DINOv2
encoder weights.

Example input · [mug.png](../../../models/manifold/mug.png)

```sh
bash tianyi/platforms/MLU_590/manifold/run.sh \
  --image /workspace/tianyi/models/manifold/mug.png --seed 42 \
  --output /outputs/mesh.ply
```

ManiFold shares [sparse downsampling](../trellis_image.py) with TRELLIS
Image Large. It sums the child voxels in a fixed order in FP32 and casts
the mean back to the input dtype.

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model manifold
```

The [HY3D-Bench evaluator](../../../../evaluation/hy3d_test_object/README.md)
downloads view 000 and the reference mesh for one test object. It reconstructs
the mesh with seed 42 and reports Chamfer-L1 after rigid alignment.

With 20,000 surface points per mesh, the MLU590 retest scored 0.02500746
against 0.02397748 on A100 (a relative difference of 4.30%).
