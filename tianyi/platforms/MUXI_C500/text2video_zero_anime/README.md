# Text2Video-Zero Anime on MetaX C500

Text2Video-Zero animates a text prompt with PAIR's
[Anime DreamBooth weights](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-anime).
This text-only run produces four 256 × 256 frames at 4 fps. It uses the
[A100 configuration](../../../models/text2video_zero_anime/config.json)
with FP16, 50 PNDM steps, guidance 7.5 and motion strengths (12, 12).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
on a host with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the
allocated render node. The first run downloads the weights from Hugging Face.

The sampler and text encoder use two A100 rounding tables. Generate any
missing tables once on an A100 and copy `outputs/a100-trig.npz` and
`outputs/ctm/rsqrt.raw` to the same paths on the C500 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.f_lite.capture
```

Run from the repository root on C500.

```sh
bash tianyi/platforms/MUXI_C500/text2video_zero_anime/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
on C500 with seeds 42–56. The CPU evaluator averages the scores across
16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_anime
```
