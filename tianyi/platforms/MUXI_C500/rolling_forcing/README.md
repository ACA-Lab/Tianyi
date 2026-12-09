# RollingForcing on MetaX C500

RollingForcing generates video from a text prompt with the author's
five-step DMD sampler. C500 shares the A100 inference entry point and
uses BF16, guidance 3 and the original rolling denoising schedule.
It produces 81 frames at 832 × 480 and 16 fps.
[Author code and license](https://github.com/TencentARC/RollingForcing/tree/a1477d09e85dc759a6a6728f55f77f59342ce388) · [RollingForcing weights](https://huggingface.co/TencentARC/RollingForcing/tree/20edee70781b8586d03f9a9a42b613f8fa8f556a) · [Wan 2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the model weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/rolling_forcing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/rolling_forcing/clip.mp4
```

The VBench runner uses the same 15 prompts and seeds as A100 and
reports the mean of 16 dimensions. With the same video encoder and
scoring pipeline, C500 scored **0.713095** and A100 scored **0.687376**.
[VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model rolling_forcing
```
