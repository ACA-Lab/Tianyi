# LTX-Video 0.9.5

The A100 run sampled 161 frames at 704 × 480 in 50 steps and encoded them at 24 fps. It uses model CPU offload and a CPU generator. [Model release](https://huggingface.co/Lightricks/LTX-Video-0.9.5/tree/e58e28c39631af4d1468ee57a853764e11c1d37e)

```sh
bash tianyi/models/ltx_video_095/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_095/sample.mp4
```

Run the 15-prompt evaluation from the repository root. The archived mean across the 16 VBench dimensions is **0.609635**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_video_095
```
