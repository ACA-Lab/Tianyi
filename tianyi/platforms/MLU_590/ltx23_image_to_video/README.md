# LTX-2.3 Dev (M001103)

The MLU590 workflow uses the 22B Dev checkpoint, Gemma FP4 text encoder and async weight offload. It saves 121 frames at 960 × 544 and 24 fps with the generated audio.

```bash
bash tianyi/platforms/MLU_590/ltx23_image_to_video/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/ltx23.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_image_to_video
```

Archived MLU590 VBench I2V macro mean **0.8652585235754812** over ten dimensions.
