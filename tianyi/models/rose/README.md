# ROSE

ROSE removes masked objects and their effects from a video. The inference entry point downloads the ROSE transformer and the Wan2.1-Fun-1.3B-InP components from Hugging Face. Use a white mask for areas to remove and a black mask elsewhere. [Author code](https://github.com/Kunbyte-AI/ROSE) · [Checkpoint](https://huggingface.co/Kunbyte/ROSE)

Example inputs · [mug-motion.mp4](mug-motion.mp4) · [mug-motion-mask.mp4](mug-motion-mask.mp4)

```bash
GPU_ID=0 tianyi/models/rose/run.sh \
  --video /workspace/tianyi/models/rose/mug-motion.mp4 --mask /workspace/tianyi/models/rose/mug-motion-mask.mp4 --output /outputs/removed.mp4
```

The command defaults to 17 frames at 720 × 480, 50 diffusion steps and 15 fps output. See the [ROSE-Bench evaluation](../../../evaluation/rose_bench/).
