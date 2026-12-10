# Wan2.2 Animate 14B

Animate a reference image with motion from a driving video. The launcher
downloads the author weights from Hugging Face, extracts the pose and face
on one A100, and generates the video with four-way FSDP and Ulysses.
[Author code](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff) · [Weights](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/cb93a225fbaf1ca100f54e79da8f994995b689b3)

Example inputs · [full-person.jpg](full-person.jpg) · [full-person-motion.mp4](full-person-motion.mp4)

```sh
GPU_ID=0,1,2,3 bash tianyi/models/wan22_animate/run.sh \
    --image /workspace/tianyi/models/wan22_animate/full-person.jpg --driver /workspace/tianyi/models/wan22_animate/full-person-motion.mp4 \
    --output /outputs/animated.mp4
GPU_ID=0,1,2,3 python3 -m evaluation.xdance_pose.evaluate
```

The archived evaluation uses the first 62 frames of one X-Dance video.
Preprocessing uses a 640 × 360 target area and pads the portrait pose and
reference to 352 × 640. The model uses seed 50 and 20 UniPC steps. The
CPU scorer compares four frame pairs and 80 visible body joints inside
the unpadded area. PCK@0.1 and PCK@0.2 were both **1.0000**, with a mean
normalized pose error of **0.0166957**. These values describe the archived
single-clip diagnostic.
[X-Dance inputs](https://huggingface.co/datasets/MCG-NJU/X-Dance/tree/da23eb05841d22367d69505bc8deb42a9e9f181f)
