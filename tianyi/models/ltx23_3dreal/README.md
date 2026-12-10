# LTX-2.3 3DREAL

Example input · [mug-motion.mp4](mug-motion.mp4)

```sh
tianyi/models/ltx23_3dreal/run.sh --video /workspace/tianyi/models/ltx23_3dreal/mug-motion.mp4 \
  --prompt "3DREAL. Make the rendered scene photorealistic and preserve its motion." \
  --output /outputs/stylized.mp4
```

The graph uses the first 17 frames at 640 × 320, an eight-step schedule with Euler ancestral CFG++, guidance 4, and a tiled VAE decode on CPU. Inference uses one A100. [Strong v2 adapter](https://huggingface.co/fal/LTX-2.3-3DREAL-LoRA)

See the [Kubric motion evaluation](../../../evaluation/kubric_motion_preservation/).
