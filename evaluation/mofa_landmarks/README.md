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
