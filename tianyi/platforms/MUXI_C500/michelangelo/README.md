# Michelangelo on MetaX C500

Michelangelo reconstructs a 3D mesh from a single image. C500 and A100 use the same FP32 image-conditioned ASLDM and CLIP checkpoints, 50 DDIM steps, guidance 7.5, and octree depth 7. The output is a PLY mesh.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model and CLIP weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/Maikou/Michelangelo/tree/8a69a699a63f6876b2948b2d771f136bb7d5c066) · [CLIP weights](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Example input · [mug.png](../../../models/michelangelo/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/michelangelo/run.sh \
  --image /workspace/tianyi/models/michelangelo/mug.png --seed 42 \
  --output /outputs/mesh.ply
```

## Evaluation

On the frozen HY3D-Bench test object, Chamfer-L1 was **0.022005** on C500 and **0.021671** on A100 at acceptance. The shared C500 environment scored **0.021918** on the same object. Evaluation fetches the image and reference mesh from the public dataset. [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model michelangelo
```
