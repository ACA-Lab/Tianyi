# LTX-2.3 CRT Animation on MetaX C500

The [CRT Animation LoRA](https://huggingface.co/lovis93/crt-animation-terminal-ltx-2.3-lora)
gives a video the look of a CRT terminal. The [A100 workflow](../../../models/ltx23_crt_animation/workflow.json)
applies the distilled LoRA at 0.5 and the CRT LoRA at 0.7. It samples 33 frames
at 576 × 320 with eight Euler ancestral CFG++ steps, CFG 4 and a BF16 denoiser.
The output plays at 24 fps.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) on a host
with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the assigned render
node. Export the A100 rounding tables once for noise, timestep embeddings and
normalization. Reuse `a100-trig.npz` if you already have it.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.ltx23_crt_animation.capture
```

Copy `outputs/a100-trig.npz` and `outputs/ltx23-crt.npz` into `outputs/` in the
C500 checkout. Run from the repository root with the shared C500 image.
The launcher downloads [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3),
[Gemma](https://huggingface.co/Comfy-Org/ltx-2) and both LoRAs on first use.
The workflow adds the CRT trigger to the prompt.

```sh
tianyi/platforms/MUXI_C500/ltx23_crt_animation/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_crt_animation/sample.mp4
```

## Evaluation

Generate one video per frozen prompt and average the 16
[VBench dimensions](../../../../evaluation/vbench_t2v/README.md).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_crt_animation
```
