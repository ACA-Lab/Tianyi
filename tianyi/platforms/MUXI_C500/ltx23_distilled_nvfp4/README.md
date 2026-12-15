# LTX-2.3 22B Distilled NVFP4 on MetaX C500

The [distilled LTX-2.3 checkpoint](https://huggingface.co/protoLabsAI/LTX-2.3-22B-distilled-NVFP4)
generates video and audio from a text prompt. The first run downloads
the checkpoint and [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2).
ComfyUI uses eager NVFP4 dequantization on both C500 and A100.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_distilled_nvfp4/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/ltx.mp4
```

The [A100 workflow](../../../models/ltx23_distilled_nvfp4/workflow.json)
runs eight Euler ancestral CFG++ steps with guidance 1 and the LTX
scheduler. The tiled CPU VAE decodes 33 frames at 576 × 320 and 24 fps.

## Evaluation

The [VBench proxy](../../../../evaluation/vbench_t2v/README.md) scores the
video stream for 15 prompts with seeds 42–56. The mean across 16 dimensions
was **0.622934** on C500 and **0.620605** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_distilled_nvfp4
```
