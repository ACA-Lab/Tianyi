# LTX 2.3 Audio Reactive on MLU590

The Audio Reactive LoRA animates a reference image in time with a fixed audio clip. This entry uses the same LTX 2.3 22B checkpoint, two LoRAs and eight-step Euler ancestral CFG++ workflow as the A100 benchmark. It writes a 576 × 320 H.264 clip with 241 frames at 24 fps and muxes the reference audio. [Model weights](https://huggingface.co/100percentrobot/LTX-2.3-Audio-Reactive-LORA)

## Inference

Example input · [bear.jpg](../../../models/ltx_audio_reactive/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx_audio_reactive/run.sh \
  --image /workspace/tianyi/models/ltx_audio_reactive/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx-audio.mp4
```

## Evaluation

The evaluator downloads the VBench I2V fixtures, generates 15 clips and scores the ten dimensions on the CPU.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_audio_reactive
```
