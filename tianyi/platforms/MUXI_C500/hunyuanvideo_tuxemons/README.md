# HunyuanVideo-tuxemons on MetaX C500

[HunyuanVideo-tuxemons](https://huggingface.co/a-r-r-o-w/HunyuanVideo-tuxemons)
is a text-to-video LoRA for [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo).
The runner downloads both from Hugging Face and adds the trigger
`Style of snomexut, ` to each prompt. The [A100 configuration](../../../models/hunyuanvideo_tuxemons/config.json)
sets the LoRA strength to 1.2 and runs 30 denoising steps with a BF16
transformer, FP16 text encoders and a tiled FP16 VAE.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. Run from the repository
root to generate a 33-frame, 768 × 768 clip at 15 fps.

```sh
bash tianyi/platforms/MUXI_C500/hunyuanvideo_tuxemons/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with CPU
seeds 42–56. The CPU judges score the clips across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuanvideo_tuxemons
```
