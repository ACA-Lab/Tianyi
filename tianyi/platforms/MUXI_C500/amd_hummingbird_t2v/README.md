# AMD Hummingbird T2V on MetaX C500

Hummingbird is AMD's distilled 0.9B text-to-video model. It generates a 512 × 320 clip from a text prompt using 26 frames at 8 fps, eight denoising steps and guidance scale 7.5. The runner uses the same [merged checkpoint](https://huggingface.co/amd/AMD-Hummingbird-T2V/tree/0d4146cb16dba6275d60e797644cdea761eee63e) as the [A100 runner](../../../models/amd_hummingbird_t2v/README.md).

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated card's render node. The first run downloads the weights from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/amd_hummingbird_t2v/run.sh \
    --prompt "A sailboat crosses a lake at sunrise" --seed 42 \
    --output /outputs/sailboat.mp4
```

The video is written to `outputs/sailboat.mp4`. The video model and the OpenCLIP text encoder run in FP16 on the C500.

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model amd_hummingbird_t2v
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42 through 56. VBench checks all 26 frames per clip and reports the mean of 16 dimensions. The C500 scores aesthetic quality, appearance style and background consistency. The other 13 dimensions run on the CPU.
