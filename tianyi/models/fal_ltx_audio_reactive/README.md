# LTX 2.3 Audio Reactive v2

Generate a clip on one A100. The v2 adapter runs at strength 1.3. The launcher fetches and verifies the five-second instrumental track used in the A100 run. The archived outputs contain 121 frames at 576 × 320 and 24 fps. [Model release](https://huggingface.co/fal/ltx2.3-audio-reactive-lora/tree/2c8770cd2b9c747be18b5232cc212fa90d13a139) · [ComfyUI workflow](workflow.json) · [Audio fixture](https://github.com/ACA-Lab/Tianyi/blob/10398f2136d0336599b10d45735e4614e0ea3e58806fefe65f7c9c633f26f2e2/tianyi/models/fal_ltx_audio_reactive/reference_beat.wav)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/fal_ltx_audio_reactive/run.sh --image /workspace/tianyi/models/fal_ltx_audio_reactive/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/fal_ltx_audio_reactive/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.779366**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model fal_ltx_audio_reactive
```
