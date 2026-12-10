# SkyReels-A1

Example inputs · [portrait.jpg](portrait.jpg) · [portrait-motion.mp4](portrait-motion.mp4)

```sh
GPU_ID=0 tianyi/models/skyreels_a1/run.sh --reference /workspace/tianyi/models/skyreels_a1/portrait.jpg \
  --driving-video /workspace/tianyi/models/skyreels_a1/portrait-motion.mp4 --output /outputs/generated.mp4
```

The sampler transfers facial motion from the driving video to the reference
portrait. It uses 10 steps, guidance 3, and 720 × 480 output at 12 fps on one
A100. It requests 49 frames and exports 47 after trimming the first two.
Weights are fetched from [SkyReels-A1](https://huggingface.co/Skywork/SkyReels-A1).

```sh
GPU_ID=0 python3 evaluation/skyreels_a1_identity/evaluate.py
```

The evaluator downloads the author example and compares 16 generated frames
against the reference portrait with ArcFace on CPU. The archived mean cosine
similarity was **0.616186**, with faces detected in all 16 sampled frames.
