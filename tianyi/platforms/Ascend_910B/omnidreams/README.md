# OmniDreams on Ascend 910B

Accept the [OmniDreams](https://huggingface.co/nvidia/omni-dreams-models) and [Cosmos Reason1](https://huggingface.co/nvidia/Cosmos-Reason1-7B) terms and run `hf auth login` on the host. The example uses the initial image and 29 Ludus frames from the A100 entry.

```bash
model=/workspace/tianyi/models/omnidreams
bash tianyi/platforms/Ascend_910B/omnidreams/run.sh \
  --image "$model/driving-initial.jpg" --condition "$model/driving-condition" \
  --prompt "Driving scene from a front-facing car camera." --output /outputs/driving.mp4
```

[Evaluate the 15 CMHT windows](../../../../evaluation/cmht_omnidreams/README.md#ascend-910b)
