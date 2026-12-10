# FlashPortrait

Animate a reference portrait with a driving video and a text prompt. The runner downloads the pinned FlashPortrait and Wan2.1 I2V weights from Hugging Face. The archived A100 run used two GPUs, Ulysses with FSDP, BF16, 30 denoising steps and 49 requested frames at 512×512. [Author code](https://github.com/Francis-Rings/FlashPortrait/tree/32f01e74d031f9e616a594369931d3712f7de6d9)

Example inputs · [portrait.jpg](portrait.jpg) · [portrait-motion.mp4](portrait-motion.mp4)

```bash
GPU_ID=0,1 tianyi/models/flashportrait/run.sh \
  --reference /workspace/tianyi/models/flashportrait/portrait.jpg --driving /workspace/tianyi/models/flashportrait/portrait-motion.mp4 \
  --prompt "A portrait with gentle camera movement" --output /outputs/generated.mp4
```

See the [author clip evaluation](../../../evaluation/flashportrait_vbench/) for the published inputs and VBench configuration.
