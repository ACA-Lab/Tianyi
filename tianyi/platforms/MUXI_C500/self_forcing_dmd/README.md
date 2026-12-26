# Self-Forcing DMD on MetaX C500

[Self-Forcing](https://github.com/guandeh17/Self-Forcing) generates a video
from text by conditioning each new block on frames it has already generated.
The [A100 configuration](../../../models/self_forcing_dmd/config.json) uses
EMA weights, four denoising steps and BF16. The output has 81 frames at
832 × 480 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your assigned C500 render node. The first run downloads
the [DMD checkpoint](https://huggingface.co/gdhe17/Self-Forcing) and
[Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
bash tianyi/platforms/MUXI_C500/self_forcing_dmd/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42 through 56. The evaluator scores the clips on CPU and reports
the mean of 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model self_forcing_dmd
```
