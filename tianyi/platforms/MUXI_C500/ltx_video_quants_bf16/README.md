# LTX-Video 0.9 2B BF16 on MetaX C500

LTX-Video animates a still image using a text prompt. The first run downloads
the [BF16 checkpoint](https://huggingface.co/MayensGuds/ltx-video-quants)
and [FP16 T5-XXL encoder](https://huggingface.co/comfyanonymous/flux_text_encoders).

## Inference

Follow the [C500 setup](../README.md#setup) and select one card. Place
`input.jpg` in the host output directory mounted at `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_quants_bf16/run.sh --image /outputs/input.jpg --prompt 'a dog running' --seed 42 --output /outputs/dog.mp4
```

The sampler runs 30 Euler steps with guidance 3. The output contains 97
frames at 512 × 768 and 25 fps.

## Evaluation

Run the [VBench-I2V](../../../../evaluation/vbench_i2v/README.md) 97-frame
proxy on the same 15 image–prompt pairs as the A100 run.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_quants_bf16
```
