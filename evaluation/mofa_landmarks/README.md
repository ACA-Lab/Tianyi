# MOFA Hybrid landmark error

```bash
python3 evaluation/mofa_landmarks/evaluate.py
```

The benchmark extracts 15 one-second driver clips from four Wikimedia
Commons videos. [The fixture](fixtures.json) records the source revisions,
timestamps and attribution. The clips drive the model and provide the reference
landmarks, so the score measures how closely the generated motion follows its
condition. Training overlap is unknown.

The scorer compares the source frame followed by the first 24 driver frames in
index order. Driver clips run at 25 fps and generated clips at 20 fps. It
divides each frame's mean landmark error by the target interocular distance
and averages the valid frame errors within each video before taking the
15-video mean. The archive recorded **0.08449425473809243** macro NME and
348 of 375 valid frames.

## MetaX C500

Follow the [MOFA setup](../../tianyi/platforms/MUXI_C500/mofa_video_hybrid/README.md#inference)
to select a card and set `TIANYI_ASSET_DIR`. The command prepares the same
15 clips as the A100 run, extracts landmarks, generates videos and writes
the mean normalized error to `outputs/mofa_video_hybrid/metrics.json`.

```sh
python3 -m evaluation.mofa_landmarks.evaluate_MUXIC500 --model mofa_video_hybrid
```

Use `--score-only` to score existing videos in the output directory.
