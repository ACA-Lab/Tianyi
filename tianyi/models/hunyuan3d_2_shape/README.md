# Hunyuan3D-2 shape generation

Generate an untextured mesh from a single image with Tencent's flow-matching shape pipeline on one A100. The run uses FP16, seed 42, 50 steps, guidance scale 5 and octree resolution 384. [Author source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a) · [Shape weights](https://huggingface.co/tencent/Hunyuan3D-2/tree/9cd649ba6913f7a852e3286bad86bfa9a2d83dcf/hunyuan3d-dit-v2-0)

## Inference

The first run downloads the weights from Hugging Face. Try the included [mug](mug.png).

```sh
bash tianyi/models/hunyuan3d_2_shape/run.sh --image /workspace/tianyi/models/hunyuan3d_2_shape/mug.png --output /outputs/shape.glb
```

## Evaluation

The [GSO evaluator](../../../evaluation/gso_tableware/README.md) combines the tableware rendering
with its foreground mask and compares the reconstructed surface with the scan.
Lower symmetric Chamfer-L1 is better.

```sh
python3 evaluation/gso_tableware/evaluate.py --model hunyuan3d_2_shape
```
