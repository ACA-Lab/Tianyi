# Hunyuan3D-2.1 shape generation

Generate an untextured mesh from a single image with Tencent's flow-matching shape pipeline on one A100. The run uses FP16, seed 42, 50 steps, guidance scale 5 and octree resolution 384. [Author source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/82920d643c0dc2f7bfd7255f45f62d386edfe60c) · [Shape weights](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-dit-v2-1)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/hunyuan3d_21_shape/run.sh --image /workspace/tianyi/models/hunyuan3d_21_shape/mug.png --output /outputs/shape.glb
python3 evaluation/gso_tableware/evaluate.py --model hunyuan3d_21_shape
```

The normalized symmetric Chamfer distance on the single Google Scanned Objects tableware fixture was **0.0307873964353364**. The recorded runner sets the Torch seed to 42 before loading the pipeline. Its output metadata also contains an unused value of 12345. [Evaluation](../../../evaluation/gso_tableware/README.md)
