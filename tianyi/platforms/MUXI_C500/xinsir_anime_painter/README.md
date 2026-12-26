# Xinsir Anime Painter on MetaX C500

Anime Painter uses a scribble and a caption to guide SDXL. The [A100 preset](../../../models/xinsir_anime_painter/config.json) generates 512 × 512 images with 50 Euler steps, guidance 7.5 and ControlNet strength 1.0. Both platforms use FP16 weights and decode with the VAE in FP32.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads [Anime Painter](https://huggingface.co/xinsir/anime-painter/tree/18185a73b6e7fe49f2f2de1bb9d7db0b74a41773) from Hugging Face and [SDXL base 1.0](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0) from ModelScope.

Example input · [avatar-line.png](../../../models/xinsir_anime_painter/avatar-line.png)

~~~sh
bash tianyi/platforms/MUXI_C500/xinsir_anime_painter/run.sh \
  --image /workspace/tianyi/models/xinsir_anime_painter/avatar-line.png \
  --prompt 'A cheerful cartoon character waves' \
  --seed 42 --output /outputs/xinsir_anime_painter/cabin.png
~~~

The C500 implementation computes the last convolution of the conditioning encoder on the CPU in groups of eight channels. It reuses the result while the control map stays the same.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) supplies captions only. The A100 generator fills the control map with RGB (127, 127, 127) for all 100 captions and uses CPU seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_anime_painter
~~~
