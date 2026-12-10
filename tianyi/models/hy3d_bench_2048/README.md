# HY3D-Bench 2048-token baseline

Reconstruct an object from its front view with the 2048-token baseline on one A100. The recorded run used 12 flow-matching steps, guidance 7.5, seed 42, octree resolution 384 and marching cubes. The pipeline loads the image encoder from the DINOv2-large snapshot used by the A100 run and the VAE from Hunyuan3D-2.1. [Author source](https://github.com/Tencent-Hunyuan/HY3D-Bench/tree/49bbb54cb034a87fec2ea5557799531c7eaca85d) · [Model](https://huggingface.co/tencent/HY3D-Bench/tree/01b29de156643f9f84cc4bdc94ff0681f54b5755/token2048) · [DINOv2](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) · [VAE](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-vae-v2-1)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/hy3d_bench_2048/run.sh --image /workspace/tianyi/models/hy3d_bench_2048/mug.png --output /outputs/mesh.glb
python3 evaluation/hy3d_test_object/evaluate.py --model hy3d_bench_2048
```

The historical single-object test scored **0.023751254824746184** in normalized symmetric Chamfer distance. [Evaluation](../../../evaluation/hy3d_test_object/README.md)
