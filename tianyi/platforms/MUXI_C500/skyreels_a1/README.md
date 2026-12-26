# SkyReels-A1 on MetaX C500

SkyReels-A1 transfers facial motion from a driving video to a portrait. The [A100 sampler](../../../models/skyreels_a1/infer.py) uses 10 steps, guidance 3 and seed 42. It requests 49 frames and trims the first two, leaving a silent 720 × 480 video at 12 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads [SkyReels-A1 and its face models](https://huggingface.co/Skywork/SkyReels-A1) on first use.

Example inputs · [portrait.jpg](../../../models/skyreels_a1/portrait.jpg) · [portrait-motion.mp4](../../../models/skyreels_a1/portrait-motion.mp4)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_a1/run.sh \
  --reference /workspace/tianyi/models/skyreels_a1/portrait.jpg \
  --driving-video /workspace/tianyi/models/skyreels_a1/portrait-motion.mp4 --seed 42 \
  --output /outputs/generated.mp4
```

## Evaluation

The [identity evaluation](../../../../evaluation/skyreels_a1_identity/README.md) downloads one example pair from the author and compares 16 frames to the portrait with ArcFace on CPU. It measures identity preservation for that pair only.

```sh
python3 -m evaluation.skyreels_a1_identity.evaluate_MUXIC500
```
