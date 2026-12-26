# STream3R on MLU590

STream3R predicts depth and world point maps from ordered RGB frames using
causal attention. The launcher uses the original checkpoint in FP32 with the
author's image preprocessing. [Checkpoint](https://huggingface.co/yslan/STream3R/tree/0af188b4c6cc7b393cc0066a23593e1f62789319) · [Author source](https://github.com/NIRVANALAN/STream3R/tree/7bdca8cf7ec206ff8b08c0941ad8286d72087d4f)

## Inference

Pass all frames in order. The model processes the frames in a single causal forward pass and writes the depth and geometry to an NPZ file.

Example inputs · [kitchen-00.jpg](../../../models/stream3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/stream3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/stream3r/run.sh \
  --images /workspace/tianyi/models/stream3r/kitchen-00.jpg \
           /workspace/tianyi/models/stream3r/kitchen-08.jpg \
  --output /outputs/geometry.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_depth/evaluate_MLU590.py --model stream3r
```

The evaluator downloads the 7-Scenes Chess sequence and scores frames 0 and
10 together, with median-scale alignment for each depth map.
[Evaluation](../../../../evaluation/seven_scenes_depth/README.md)
