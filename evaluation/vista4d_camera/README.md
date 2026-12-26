# Vista4D camera evaluation

```bash
GPU_ID=0 python -m evaluation.vista4d_camera.evaluate
```

The evaluator selects the first 15 distinct videos in the pinned author metadata, takes the first listed camera for each and assigns seeds 42–56. The dataset is streamed from Hugging Face and the selected reconstructions and camera paths are extracted locally.

CLIP ViT-L/14 compares the prompt to the first, middle and last frames of each generated clip. Prompts are truncated at 77 tokens. The archived A100 mean cosine score is **0.2780101239681244**. This proxy measures text alignment. The evaluator writes per-frame and aggregate scores to `clip_frame_text.json`.

Use `--score-only` to score existing clips in `videos/` under the output directory.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the allocated render node. The
[C500 launcher](../../tianyi/platforms/MUXI_C500/vista4d/) uses the same
15 camera paths and seeds as A100. It renders each path, generates a clip
and runs the shared CLIP scorer.

~~~sh
python3 -m evaluation.vista4d_camera.evaluate_MUXIC500
~~~

Outputs go to `outputs/vista4d/camera_muxic500/`. Vista4D skips existing
clips, so choose a fresh `--output-dir` to regenerate all 15. To rescore a
completed run, pass `--score-only` with the same `--output-dir`.
