# Hunyuan3D-2.1 shape generation

Generate an untextured mesh from a single image with Tencent's flow-matching shape pipeline on one A100. The run uses FP16, seed 42, 50 steps, guidance scale 5 and octree resolution 384. [Author source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/82920d643c0dc2f7bfd7255f45f62d386edfe60c) · [Shape weights](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-dit-v2-1)

## Inference

The first run downloads the weights from Hugging Face. Try the included [mug](mug.png).

```sh
bash tianyi/models/hunyuan3d_21_shape/run.sh --image /workspace/tianyi/models/hunyuan3d_21_shape/mug.png --output /outputs/shape.glb
```

## Evaluation

The [GSO evaluator](../../../evaluation/gso_tableware/README.md) combines the tableware rendering
with its foreground mask and compares the reconstructed surface with the scan.
Lower symmetric Chamfer-L1 is better.

```sh
python3 evaluation/gso_tableware/evaluate.py --model hunyuan3d_21_shape
```
