# LTX-2.3 Audio Reactive v2 on MLU590

[LTX-2.3 Audio Reactive v2](https://huggingface.co/fal/ltx2.3-audio-reactive-lora/tree/2c8770cd2b9c747be18b5232cc212fa90d13a139) syncs motion to the [five-second beat](../../../models/fal_ltx_audio_reactive/README.md) downloaded by the launcher. The workflow combines the distilled LoRA at strength 0.5 with the audio-reactive adapter at 1.3. It adds the beat instructions to your prompt.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/fal_ltx_audio_reactive/workflow.json).

Example input · [bear.jpg](../../../models/fal_ltx_audio_reactive/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/fal_ltx_audio_reactive/run.sh \
  --image /workspace/tianyi/models/fal_ltx_audio_reactive/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/fal_ltx_audio_reactive/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 121 frames at 576 × 320 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model fal_ltx_audio_reactive
```

The mean across ten dimensions was **0.789203** on MLU590 and **0.779366** on A100.
Per-dimension scores are in `outputs/fal_ltx_audio_reactive/vbench-i2v15-mlu590/vbench_metrics.json`.
