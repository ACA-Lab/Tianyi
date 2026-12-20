# LTX-2 Camera Control Static on MetaX C500

The Static LoRA keeps the camera fixed while subjects move. The [LTX-2 workflow](../../../models/ltx2_camera_static/workflow.json) uses the camera adapter at strength 1 and the distilled LoRA at 0.5 for both the denoiser and text encoder. Eight Euler ancestral CFG++ steps at CFG 4 produce 65 frames with audio at 576 × 320 and 24 fps.

## Inference

Run from the repository root with the shared C500 image. The launcher downloads the [Static adapter](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Static), [LTX-2 checkpoint and distilled LoRA](https://huggingface.co/Lightricks/LTX-2) and [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) on first use.

```sh
tianyi/platforms/MUXI_C500/ltx2_camera_static/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx2_camera_static/sample.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_static
```

The standalone [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts. The mean across 16 dimensions was **0.629144** on C500 and **0.650268** in the A100 archive.
