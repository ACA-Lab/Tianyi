# SkyReels-A1 on MLU590

[SkyReels-A1](https://github.com/SkyworkAI/SkyReels-A1) transfers facial motion from a driving video to a portrait. The first run downloads the [video and face models](https://huggingface.co/Skywork/SkyReels-A1) from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The BF16 sampler uses 10 steps and guidance 3. It generates 49 frames and drops the first two. The silent output is 720 × 480 at 12 fps.

Example inputs · [portrait.jpg](../../../models/skyreels_a1/portrait.jpg) · [portrait-motion.mp4](../../../models/skyreels_a1/portrait-motion.mp4)

```bash
bash tianyi/platforms/MLU_590/skyreels_a1/run.sh \
  --reference /workspace/tianyi/models/skyreels_a1/portrait.jpg \
  --driving-video /workspace/tianyi/models/skyreels_a1/portrait-motion.mp4 --seed 42 \
  --output /outputs/generated.mp4
```

## Evaluation

The evaluator downloads one portrait and driving video from the author. ArcFace compares 16 evenly spaced frames with the portrait on CPU. The mean cosine similarity, face detection coverage and per-frame scores are in `outputs/skyreels_a1/identity_metrics.json`.

```bash
python3 evaluation/skyreels_a1_identity/evaluate_MLU590.py --model skyreels_a1
```
