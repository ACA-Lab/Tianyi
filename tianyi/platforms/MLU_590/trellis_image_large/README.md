# TRELLIS Image Large on MLU590

[TRELLIS Image Large](https://huggingface.co/JeffreyXiang/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96)
reconstructs a mesh from one image. An alpha mask separates the object from
the background. The model samples a sparse grid and then a structured latent,
using eight steps per stage and seed 42.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590).
The CPU handles the sparse grid's attention and two projections to match
A100 rounding. The image encoder, denoisers and mesh decoder run on the MLU.

The timestep embedding uses the same exponential table as ERNIE-Image.
If the shared cache lacks `$HF_HOME/tianyi/a100-ernie/positive.bin`, run the
[table builder](../ernie_image_q4_k_m/tables.py) once on an A100 with PyTorch
2.6.0+cu124 and share that file with the MLU host.

The first run downloads
the TRELLIS weights from Hugging Face and DINOv2 weights from Meta.

Example input · [mug.png](../../../models/trellis_image_large/mug.png)

```sh
bash tianyi/platforms/MLU_590/trellis_image_large/run.sh \
  --image /workspace/tianyi/models/trellis_image_large/mug.png --seed 42 \
  --output /outputs/mesh.ply
```

## Evaluation

[HY3D-Bench](../../../../evaluation/hy3d_test_object/README.md) downloads
view 000 and the watertight mesh for one test object. The evaluator reports
symmetric Chamfer-L1 after bounding-box normalization and rigid alignment.

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model trellis_image_large
```
