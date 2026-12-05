# LTX-2.3 Audio Reactive v2 (M000632)

The workflow applies the distilled LoRA at 0.5 and the audio-reactive LoRA at 1.3. It uses the archived five-second reference beat and encodes 121 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/fal_ltx_audio_reactive/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/ltx23-audio.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model fal_ltx_audio_reactive
```

Archived MLU590 VBench I2V macro mean **0.7892027153247295** over ten dimensions.
