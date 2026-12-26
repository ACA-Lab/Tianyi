# Motion Consistency Model on MetaX C500

[Motion Consistency Model](https://huggingface.co/yhzhai/mcm) generates
short videos in four denoising steps. The runner merges the LAION adapter
into [ModelScope 1.7B](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b)
and runs CLIP with eager attention to preserve its causal mask.

## Generate a clip

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. From the
repository root, use the shared C500 image to generate a clip.

```sh
bash tianyi/platforms/MUXI_C500/motion_consistency_model/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The [A100 configuration](../../../models/motion_consistency_model/config.json)
uses FP16, CPU offload, LCM guidance 1.0 and timestep scaling 4.0.
The output has 16 frames at 256 × 256 and plays at 7 fps.

## Evaluate

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the 15 fixed
prompts with seeds 42 through 56 and averages 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motion_consistency_model
```
