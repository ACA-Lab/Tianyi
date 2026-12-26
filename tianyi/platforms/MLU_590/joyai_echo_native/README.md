# JoyAI-Echo on MLU590

[JoyAI-Echo](https://github.com/jd-opensource/JoyAI-Echo/tree/072cd07c454a2d6bf66957dbf8ddb86cc958dbd7) generates video and sound from a text prompt. This version uses the native BF16 engine. It encodes prompts with Gemma, releases the text encoder and then loads the generator and decoders.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The launcher downloads the [release checkpoint](https://huggingface.co/jdopensource/JoyAI-Echo) from Hugging Face and [Gemma 3 12B](https://modelscope.cn/models/google/gemma-3-12b-it) from ModelScope. If the noise tables are missing, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

~~~sh
tianyi/platforms/MLU_590/joyai_echo_native/run.sh \
  --prompt "A bicycle rolls past a shop as a bell rings." \
  --seed 42 --output /outputs/bicycle.mp4
~~~

The eight-step sampler produces 121 frames at 832 × 480 and 25 fps. The MP4 includes a 48 kHz stereo track.

## VBench

~~~sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model joyai_echo_native
~~~

VBench scores the visual stream across 16 dimensions for 15 prompts. The videos and scores are saved under `outputs/joyai_echo_native/vbench-t2v15-mlu590/`.
