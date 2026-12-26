# 7-Scenes valid-depth two-frame evaluation

```sh
python3 evaluation/seven_scenes_valid_depth/evaluate.py --model align3r_depthpro
```

The evaluator fetches Chess sequence 03 and fuses the two RGB views at frames 0 and 10. It backprojects positive Kinect depths at 224 × 224 with scaled 640 × 480 intrinsics. Each predicted point map uses its own scale, fitted to the ratio of median reference and predicted point distances to the camera. The predicted cloud retains all finite outputs. Sampling every tenth point from each cloud gives two directed mean nearest-neighbor distances; their average is the frame score. [Microsoft 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)

| Frame | Valid depth pixels | Recorded Chamfer distance (m) |
| --- | ---: | ---: |
| 0 | 42,823 | 0.4206956563845011 |
| 10 | 44,514 | 0.3404044848289942 |
| **Mean** | | **0.38055007060674767** |

The earlier 0.4365092234269062 m score for these predictions included zero-depth pixels. The current score excludes those pixels. Global alignment and trajectory scoring lie outside this two-frame evaluation. The script writes the point maps, confidence maps and per-frame metrics under `outputs/align3r_depthpro/seven_scenes_valid_depth/`.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/align3r_depthpro/README.md).
The evaluator downloads Chess sequence 03 and scores only frames 0 and 10.
It uses the same valid-depth mask and per-frame scale as the A100 evaluation.

```sh
python3 -m evaluation.seven_scenes_valid_depth.evaluate_MUXIC500 --model align3r_depthpro
```

The two-frame mean was 0.380588 m on C500 and 0.380550 m on A100.
Per-frame distances and scale factors are in
`outputs/align3r_depthpro/seven_scenes_valid_depth_muxic500/metrics.json`.
