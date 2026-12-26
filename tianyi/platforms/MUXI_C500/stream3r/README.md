# STream3R on MetaX C500

STream3R estimates depth, camera poses and 3D points from ordered RGB frames. In causal mode each frame can attend to the frames that precede it. C500 uses the same checkpoint, preprocessing and causal mode as A100. Masked FP32 attention in the camera head uses PyTorch's math kernel on C500. [Model weights](https://huggingface.co/yslan/STream3R/tree/0af188b4c6cc7b393cc0066a23593e1f62789319) · [Author source](https://github.com/NIRVANALAN/STream3R/tree/7bdca8cf7ec206ff8b08c0941ad8286d72087d4f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face. Pass the frames in capture order. The resulting NPZ contains depth, world points, confidence maps and camera poses.

Example inputs · [kitchen-00.jpg](../../../models/stream3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/stream3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/stream3r/run.sh \
  --images /workspace/tianyi/models/stream3r/kitchen-00.jpg \
           /workspace/tianyi/models/stream3r/kitchen-08.jpg \
  --output /outputs/geometry.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_depth/evaluate_MUXIC500.py --model stream3r
```

The evaluator downloads the Microsoft 7-Scenes data and runs Chess sequence 03 frames 0 and 10 together. It aligns scale separately for each frame and averages their relative depth errors. The mean AbsRel was **0.076999** on C500 and **0.076969** on A100. [Evaluation](../../../../evaluation/seven_scenes_depth)
