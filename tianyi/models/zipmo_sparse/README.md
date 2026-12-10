# ZipMo sparse planner

Predict point trajectories from a video start frame and sparse motion conditions on one A100. The planner uses BF16 and returns four candidates per condition by default. The input track file maps video names to entries with a `tracks` tensor in ZipMo's `(N, 64, 2)` format. Match each key to an `original-<key>.mp4` file. [Code](https://github.com/CompVis/long-term-motion/tree/d0f8b4b9db8a2ee43b7a5fa751de66e1c5d29ff2) · [Checkpoint](https://huggingface.co/CompVis/ZipMo/tree/249d553f739303b4fa29dbe7db6a89ec632225dc)

Example inputs · [videos](videos/) · [mug-tracks.pt](mug-tracks.pt)

```sh
tianyi/models/zipmo_sparse/run.sh --video-dir /workspace/tianyi/models/zipmo_sparse/videos \
  --tracks /workspace/tianyi/models/zipmo_sparse/mug-tracks.pt --output /outputs/results.pt
```

```sh
python3 -m evaluation.zipmo_pexels.evaluate
```

The evaluation downloads the fixed ten Pexels clips and track annotations from the authors' Drive folder. It samples four trajectories per query at 1, 2, 4, 8 and 16 pokes using 50 steps and seed 43. The archived four-poke **Min_MSE was 19.95053**. The paper uses a larger sample and eight candidates. [Evaluation data](https://drive.google.com/drive/folders/1ddt4gPIbfnvnARRjL1YdWYpGS0J3tASN)
