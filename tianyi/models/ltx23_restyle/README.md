# LTX-2.3 ReStyle IC-LoRA

ReStyle uses a reference image to change the visual style of a clip. The CUDA 12.4 launcher downloads the LTX-2.3 base, text encoder and [ReStyle adapter](https://huggingface.co/Cseti/LTX2.3-22B_ReStyle_IC-LoRA/tree/9c1c4326e9eb9e6bfca274ee535604085000618a) from Hugging Face.

Example inputs · [flux-clay.jpg](flux-clay.jpg) · [mug-motion.mp4](mug-motion.mp4)

```bash
GPU_ID=0 tianyi/models/ltx23_restyle/run.sh \
    --video /workspace/tianyi/models/ltx23_restyle/mug-motion.mp4 --reference /workspace/tianyi/models/ltx23_restyle/flux-clay.jpg \
    --prompt "Apply the reference style while preserving subjects and motion." \
    --output outputs/restyled.mp4
```

Supply a 24 fps source with at least 97 frames. The workflow uses the style image as the first guide and source frames 1–96 as the rest. See the [100-pair evaluation](../../../evaluation/ltx23_restyle/).
