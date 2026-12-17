# LLM-grounded Video Diffusion on MLU590

[LLM-grounded Video Diffusion](https://huggingface.co/longlian/text-to-video-lvd-zs) uses GLIGEN boxes to place subjects in a video. The shared A100 loader downloads the FP16 ZeroScope checkpoint and its custom pipeline from Hugging Face. Each clip has eight 256 × 256 frames at 8 fps.

## Inference

For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4. Copy `sin.raw` and `cos.raw` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host. The sampler uses them to reproduce the initial noise from the seed.

```bash
mkdir -p outputs
echo '{"phrases":["a red bicycle"],"boxes":[[0.08,0.18,0.92,0.84]]}' > outputs/layout.json
bash tianyi/platforms/MLU_590/llm_grounded_video_diffusion/run.sh \
  --prompt 'a red bicycle' --layout /outputs/layout.json --seed 42 --output /outputs/lvd.mp4
```

Boxes use normalized coordinates `[left, top, right, bottom]`. For motion, replace `boxes` with `boxes_per_frame` and provide one list of boxes per frame.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model llm_grounded_video_diffusion
```

Both platforms use the same 15 prompts and [layouts](../../../../evaluation/vbench_t2v/lvd_layouts.json), seeds 42–56, 16 DDIM steps and guidance 7.5. VBench scores the one-second clips on CPU across 16 dimensions.
