# Vista4D camera evaluation

```bash
GPU_ID=0 python -m evaluation.vista4d_camera.evaluate
```

The evaluator selects the first 15 distinct videos in the pinned author metadata, takes the first listed camera for each and assigns seeds 42–56. The dataset is streamed from Hugging Face and the selected reconstructions and camera paths are extracted locally.

CLIP ViT-L/14 compares the prompt to the first, middle and last frames of each generated clip. Prompts are truncated at 77 tokens. The archived mean cosine score is **0.2780101239681244**. This proxy measures text alignment. The evaluator writes per-frame and aggregate scores to `clip_frame_text.json`.

Use `--score-only` to score existing clips in `videos/` under the output directory.
