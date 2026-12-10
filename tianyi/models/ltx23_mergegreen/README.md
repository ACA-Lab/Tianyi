# LTX-2.3 MergeGreen IC-LoRA

MergeGreen connects the first and last 16 frames of a video window. The ComfyUI
workflow fills the middle 65 frames at 576 × 320 and 24 fps with eight Euler
ancestral steps on one A100. [Model card](https://huggingface.co/siraxe/MergeGreen_IC-lora_ltx2.3)

Example input · [road-green-gap.mp4](road-green-gap.mp4)

```sh
bash tianyi/models/ltx23_mergegreen/run.sh --video /workspace/tianyi/models/ltx23_mergegreen/road-green-gap.mp4 \
  --prompt 'Connect the beginning and ending smoothly' --seed 42 \
  --output /outputs/mergegreen.mp4
```

[Five-window transition evaluation](../../../evaluation/vcbench_transition/)
