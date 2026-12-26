# fal LTX 2.3 Audio Reactive v2 on MetaX C500

The [fal v2 LoRA](https://huggingface.co/fal/ltx2.3-audio-reactive-lora) animates a still image to a five-second instrumental beat. The [A100 workflow](../../../models/fal_ltx_audio_reactive/workflow.json) applies the adapter at strength 1.3 and generates 121 frames at 576 × 320 with eight Euler ancestral CFG++ steps and guidance 4.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and the beat track on first use.

Example input · [bear.jpg](../../../models/fal_ltx_audio_reactive/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/fal_ltx_audio_reactive/run.sh \
  --image /workspace/tianyi/models/fal_ltx_audio_reactive/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses the same track for all 15 image and caption pairs. It scores the video stream on ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model fal_ltx_audio_reactive
```
