# AnyLight on HY3D-Bench

The benchmark uses the first 50 matching image and mesh IDs from the Barbie
Dolls shard of HY3D-Bench. The first image shows the subject in Material
Preview and the second uses Blender Cycles lighting. ImgEdit Judge scores
lighting fidelity, preservation of the subject and pose, and visual
quality. The 50-pair aligned run scored **0.730** on C500 and **0.728** on
A100 with Diffusers 0.39.0. [HY3D-Bench on Hugging Face](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0)

```sh
python3 -m evaluation.anylight.evaluate_MUXIC500 --model anylight
```

The evaluator downloads the source archives and recreates the paired inputs.
For an exact replay, put the 50 `NN_image1_material_preview.png` and 50
`NN_image2_blender_cycles.png` files in the output directory's
`frozen_inputs` subdirectory. The evaluator verifies those files against
the archived pair manifest.
[C500 inference](../../tianyi/platforms/MUXI_C500/anylight/README.md)
