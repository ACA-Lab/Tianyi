# LTX 2.3 Audio-Reactive LoRA on MetaX C500

This adapter animates a reference image in time with a fixed audio beat. The workflow uses BF16 and produces 241 frames at 576 × 320 and 24 fps. It runs eight Euler ancestral CFG++ steps with guidance 4. The launcher downloads the LTX 2.3 checkpoint, text encoder, LoRAs and reference audio on first use. [Audio-Reactive LoRA](https://huggingface.co/100percentrobot/LTX-2.3-Audio-Reactive-LORA/tree/e4d82b5cdb4d59f4de70698aaf53424d186c9b04)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltx_audio_reactive/bear.jpg)

~~~sh
tianyi/platforms/MUXI_C500/ltx_audio_reactive/run.sh \
  --image /workspace/tianyi/models/ltx_audio_reactive/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/audio-reactive.mp4
~~~

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) generates one clip per reference image and caption, using the same audio beat for all 15 clips. It scores the video stream.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_audio_reactive
~~~
