# LTX-Video 0.9.8 2B Distilled on MetaX C500

[LTX-Video 2B Distilled](https://huggingface.co/oxide-lab/LTX-Video-0.9.8-2B-distilled/tree/97a56ae43148edc6a4d26efc9e35811458ad9a24) turns a text prompt into a 97-frame clip at 768 × 512 and 25 fps. The C500 implementation runs the [Candle sampler](https://github.com/FerrisMind/candle-video/tree/ebe43c414d2519535357113cad22d15fba0ce900) in PyTorch using Lightricks' transformer and VAE.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to your card's render node. The launcher downloads the [same checkpoint and GGUF text encoder as A100](../../../models/candle_ltx_video_098_2b/config.json). The CPU encodes the prompt with T5. C500 runs the transformer and VAE in BF16 with seven Euler steps and guidance 1.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/candle_ltx_video_098_2b/run.sh \
  --prompt 'A cat playing with a ball of yarn' --seed 42 --output /outputs/ltx-2b.mp4
~~~

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 lossless RGB videos and averages 16 scores. The mean was **0.693322** on C500 and **0.717226** on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model candle_ltx_video_098_2b
~~~
