# LLM-grounded Video Diffusion

The [ZeroScope-based checkpoint](https://huggingface.co/longlian/text-to-video-lvd-zs) takes a text prompt and GLIGEN phrases and boxes. It runs on one A100 and generates eight 256 × 256 frames at 8 fps. The checkpoint is downloaded from Hugging Face under the upstream noncommercial terms.

```bash
tianyi/models/llm_grounded_video_diffusion/run.sh --prompt 'a red bicycle' \
  --layout outputs/layout.json --output outputs/lvd.mp4
```

Use `{"phrases":["a red bicycle"],"boxes":[[0.08,0.18,0.92,0.84]]}` for a static layout. For moving subjects, replace `boxes` with the eight lists of boxes in `boxes_per_frame`. Coordinates are normalized `[x_min, y_min, x_max, y_max]`.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model llm_grounded_video_diffusion
```

The archived VBench mean was 0.3488563051945253 over 15 prompts with fixed layouts derived from the prompt text. The temporal dimensions describe one-second clips.
