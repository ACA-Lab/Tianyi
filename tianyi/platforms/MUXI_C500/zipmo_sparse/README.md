# ZipMo sparse planner on MetaX C500

ZipMo predicts point trajectories from the first video frame and sparse motion conditions. Both launchers use the published checkpoint, BF16, and 50 sampling steps. Each input key matches an `original-<key>.mp4` and a `(N, 64, 2)` track tensor. [Author code](https://github.com/CompVis/long-term-motion/tree/d0f8b4b9db8a2ee43b7a5fa751de66e1c5d29ff2) · [Checkpoint](https://huggingface.co/CompVis/ZipMo/tree/249d553f739303b4fa29dbe7db6a89ec632225dc)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/zipmo_sparse/run.sh \
  --video-dir /outputs/videos --tracks /outputs/tracks.pt --output /outputs/results.pt
```

The [Pexels evaluation](../../../../evaluation/zipmo_pexels/README.md) uses ten fixed clips, seed 43 and four candidates at each poke count. It reports the authors' trajectory metrics, including Min_MSE at four pokes.

```sh
python3 -m evaluation.zipmo_pexels.evaluate_MUXIC500
```
