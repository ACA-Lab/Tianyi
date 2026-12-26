# RollingForcing on MetaX C500

RollingForcing generates video from a text prompt. C500 and A100 use the
same five-step DMD sampler and regular generator weights in BF16.
Each clip contains 81 frames at 832 × 480 and 16 fps.
[Author code and license](https://github.com/TencentARC/RollingForcing/tree/a1477d09e85dc759a6a6728f55f77f59342ce388) · [RollingForcing weights](https://huggingface.co/TencentARC/RollingForcing/tree/20edee70781b8586d03f9a9a42b613f8fa8f556a) · [Wan 2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the model weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/rolling_forcing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/rolling_forcing/clip.mp4
```

The runner generates 15 clips on C500 with seeds 42–56 and scores them on CPU.
With PyAV 13.1.0 on both platforms, the mean across 16 dimensions was
**0.713095** on C500 and **0.687376** on A100. The original A100
archive used different encoding settings and scored **0.689741**.
[VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model rolling_forcing
```
