# TemporalDiff on MetaX C500

TemporalDiff uses a motion adapter with Stable Diffusion 1.5 to animate a
text prompt. It uses FP16, 30 DDIM steps, linear betas, linspace timesteps
and guidance 7.5. It writes 16 frames at 512 × 512 and 8 fps. On C500,
the seed produces the A100 Philox layout for the initial latents.
[Motion weights](https://huggingface.co/CiaraRowles/TemporalDiff/tree/f48c5612d9be1e3867530310e9d5f3e2f38964cd)
· [Stable Diffusion weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Build the shared image from the repository root and select the render node
for your C500. Weights and configuration are downloaded on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/temporal_diff/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/temporaldiff.mp4
```

Evaluation generates one clip for each of the same 15 prompts and seeds as
A100. The CPU scorer averages the 16 VBench dimensions.
[VBench setup and fixtures](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model temporal_diff
```
