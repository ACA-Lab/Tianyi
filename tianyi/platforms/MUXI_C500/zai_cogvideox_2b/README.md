# CogVideoX-2B on MetaX C500

[CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01)
turns a text prompt into a 720 × 480 video. The C500 script downloads the
Diffusers checkpoint from Hugging Face and uses the
[A100 settings](../../../models/zai_cogvideox_2b/config.json) for FP16
inference. The full pipeline runs on one card with VAE slicing and tiling.

## Generate a clip

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. Build the
shared image and run the following commands from the repository root.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/zai_cogvideox_2b/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

The model uses 50 DDIM steps and guidance scale 6. The resulting
`outputs/swimmer.mp4` contains 49 frames at 8 fps.

## Evaluate on VBench

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model zai_cogvideox_2b
```

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with seeds 42–56 and averages all 16 dimension scores.
Using FFmpeg 7.0.2 and the same CPU scorer, CogVideoX-2B scored 0.698445
on A100 and 0.697291 on C500.
