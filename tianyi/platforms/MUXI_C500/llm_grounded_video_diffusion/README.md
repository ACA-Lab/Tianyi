# LLM-grounded Video Diffusion on MetaX C500

This ZeroScope-based model takes a prompt and a layout of GLIGEN phrases and
boxes. It uses 16 FP16 denoising steps and guidance 7.5 to generate eight
256 × 256 frames at 8 fps. The launcher downloads the pinned checkpoint and
pipeline on first use. [Official release and license](https://huggingface.co/longlian/text-to-video-lvd-zs/tree/25346f3d5b0e5926d6961025fb6338c53aa53c4f)

Build the shared image and put the layout in the host `outputs` directory.
Coordinates are normalized in `[x_min, y_min, x_max, y_max]` order. For a
moving object, use `boxes_per_frame` with one list of boxes per frame.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
mkdir -p outputs
printf '%s\n' '{"phrases":["a red bicycle"],"boxes":[[0.08,0.18,0.92,0.84]]}' > outputs/layout.json
bash tianyi/platforms/MUXI_C500/llm_grounded_video_diffusion/run.sh \
  --prompt 'a red bicycle' --layout /outputs/layout.json --seed 42 --output /outputs/lvd.mp4
```

Evaluation uses the same 15 prompts, seeds, and hand-authored layouts as
A100. The 16 VBench scores describe one-second clips with those layouts.
[VBench fixtures and layouts](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model llm_grounded_video_diffusion
```
