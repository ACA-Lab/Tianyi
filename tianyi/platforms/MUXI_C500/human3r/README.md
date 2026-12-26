# Human3R on MetaX C500

Human3R estimates the camera trajectory of an ordered RGB sequence. The C500
launcher uses the same ViT-L/896 checkpoint and recurrent TTT3R inference as
A100, with 512-pixel input processing, a reset interval of 100 and seed 42. It
writes camera-to-world matrices as a NumPy array.
[Checkpoint](https://huggingface.co/faneggg/human3r/tree/1902f6b702547870994f15413ed4c61b19dca6b6)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Pass frames in time order.

Example inputs · [person-frame-1.jpg](../../../models/human3r/person-frame-1.jpg) · [person-frame-2.jpg](../../../models/human3r/person-frame-2.jpg)

```sh
bash tianyi/platforms/MUXI_C500/human3r/run.sh \
  --frames /workspace/tianyi/models/human3r/person-frame-1.jpg \
           /workspace/tianyi/models/human3r/person-frame-2.jpg \
  --output /outputs/poses.npy
```

The evaluation uses the first 16 RGB frames of TUM RGB-D walking_xyz. It aligns
the predicted trajectory to the tracked poses and reports trajectory and
relative pose errors. [Evaluation](../../../../evaluation/tum_walking/README.md)

```sh
python3 -m evaluation.tum_walking.evaluate_MUXIC500 --model human3r
```
