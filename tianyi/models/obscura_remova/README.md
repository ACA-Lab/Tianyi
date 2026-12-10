# Obscura Remova

Remove foreground occlusions from a 1280 × 736 video using the Obscura Remova LoRA and the LTX 2.3 22B base. The one-A100 workflow takes 97 frames and writes a 25 fps MP4. It uses LoRA strength 1.25 and the public LTX 2.3 rank-384 distilled LoRA at strength 0.4, matching the archived run. [Author model](https://huggingface.co/WepeNerd/Obscura_Remova/tree/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b)

Example input · [room-motion.mp4](room-motion.mp4)

```bash
GPU_ID=0 tianyi/models/obscura_remova/run.sh \
  --video /workspace/tianyi/models/obscura_remova/room-motion.mp4 \
  --prompt 'Remove the foremost painted stripe from the wall.' \
  --output /outputs/obscura_remova/generated.mp4
```

The existing CUDA 12.4 ComfyUI environment supplies the LTX nodes. The launcher fetches model weights from Hugging Face. See the [author demo evaluation](../../../evaluation/obscura_remova_demo/).
