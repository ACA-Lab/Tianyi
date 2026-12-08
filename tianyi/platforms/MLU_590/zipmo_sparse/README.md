# ZipMo sparse planner on MLU590

ZipMo predicts point trajectories from a video's first frame and a small set of known start and end points. The planner and decoder run in BF16 on one MLU590. Latent denormalization uses the original FP64 arithmetic on CPU. [Code](https://github.com/CompVis/long-term-motion/tree/d0f8b4b9db8a2ee43b7a5fa751de66e1c5d29ff2) · [Checkpoint](https://huggingface.co/CompVis/ZipMo/tree/249d553f739303b4fa29dbe7db6a89ec632225dc)

Use the shared `tianyi:mlu590-comfyui` image built from `dockerfiles/Dockerfile_MLU590`. Put the inputs in `outputs/`. The track file maps each video key to a `tracks` tensor of shape `(N, 64, 2)`, with a matching `original-<key>.mp4` under the video directory.

```sh
tianyi/platforms/MLU_590/zipmo_sparse/run.sh --video-dir /outputs/videos \
  --tracks /outputs/tracks.pt --output /outputs/results.pt
```

```sh
python3 evaluation/zipmo_pexels/evaluate_MLU590.py --model zipmo_sparse
```

The evaluation downloads the ten Pexels clips and annotations used by the A100 run. It samples four candidates for each of the five poke counts (1, 2, 4, 8 and 16) with 50 steps and seed 43. Scores, including four-poke Min_MSE, go to `outputs/zipmo_pexels/metrics.json`. [Evaluation data](https://drive.google.com/drive/folders/1ddt4gPIbfnvnARRjL1YdWYpGS0J3tASN)
