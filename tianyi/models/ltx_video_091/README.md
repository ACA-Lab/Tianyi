# LTX-Video 0.9.1

The A100 run sampled 161 frames at 704 × 480 in 50 steps and encoded them at 24 fps. It uses model CPU offload, VAE tiling and a CPU generator. [Model release](https://huggingface.co/Lightricks/LTX-Video-0.9.1/tree/0dfb9a9b26f48256bbafc4e9fa337445ff76dc1c)

```sh
bash tianyi/models/ltx_video_091/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_091/sample.mp4
```

Run the 15-prompt evaluation from the repository root. The archived mean across the 16 VBench dimensions is **0.588358**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_video_091
```
