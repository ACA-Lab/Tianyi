# Show-1 SR1 on MetaX C500

[Show-1 SR1](https://huggingface.co/showlab/show-1-sr1) upscales the 29
interpolated frames in the [Show-1 cascade](../../../models/show_1_sr1/).
It processes eight frames at a time, with one frame shared between windows.
The final SR2 stage produces a 576 × 320 video at 8 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Set `HF_TOKEN`
for access to [DeepFloyd IF-II-L](https://huggingface.co/DeepFloyd/IF-II-L-v1.0).
The first run downloads the [five checkpoints](../../../models/show_1_sr1/config.json)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/show_1_sr1/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/show-1.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) runs the full FP16
cascade for 15 prompts with CPU seeds 42–56. The CPU scorer averages
16 dimensions across the final videos.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_sr1
```
