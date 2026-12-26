# MOFA-Video Hybrid on MLU590

[MOFA-Video Hybrid](https://github.com/MyNiuuu/MOFA-Video/tree/3ad3b546da4ce0a2cc8aa72f2f8028fbf788c8cd/MOFA-Video-Hybrid) animates a portrait using facial landmarks from a driver video. This example follows the face with a mask and leaves the manual motion tracks empty. The trajectory and landmark scales are 0.6 and 1.0.

## Inference

Keep the face visible throughout the clip. The shared MLU590 image downloads the [weights](https://huggingface.co/MyNiuuu/MOFA-Video-Hybrid/tree/dd58387ab6eb1d050871f23426a953a8161e8c27) on first use. Each request uses seed 42 and 25 Euler steps.

Example inputs · [sample-request.json](../../../models/mofa_video_hybrid/sample-request.json) · [portrait.jpg](../../../models/mofa_video_hybrid/portrait.jpg) · [portrait-first-25.mp4](../../../models/mofa_video_hybrid/portrait-first-25.mp4)

```sh
bash tianyi/platforms/MLU_590/mofa_video_hybrid/run.sh \
  --requests /workspace/tianyi/models/mofa_video_hybrid/sample-request.json
```

## Evaluation

```sh
python3 evaluation/mofa_landmarks/evaluate_MLU590.py --model mofa_video_hybrid
```

The evaluator downloads the [Wikimedia Commons videos](../../../../evaluation/mofa_landmarks/fixtures.json) and uses the first frame of each of 15 clips as its portrait. It pairs frames by index because the driver runs at 25 fps and the output at 20 fps.

The score averages landmark error over valid frames in each clip, then over clips. Errors are normalized by the distance between the eyes. Lower is better. See `outputs/mofa_video_hybrid/metrics.json` for the score and frame counts. Use `--score-only` to reuse generated videos.
