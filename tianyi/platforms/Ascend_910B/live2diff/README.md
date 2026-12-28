# Live2Diff on Ascend 910B

Live2Diff downloads the [motion weights](https://huggingface.co/Leoxing/Live2Diff), SD 1.5, MiDaS and the LCM LoRA from Hugging Face.

```bash
tianyi/platforms/Ascend_910B/live2diff/run.sh --video /workspace/tianyi/models/live2diff/road-motion.mp4 --prompt "watercolor illustration of a winding road through hills" --output /outputs/watercolor.gif
tianyi/platforms/Ascend_910B/live2diff/run.sh --evaluate
```

[Edge evaluation](../../../../evaluation/live2diff_edge/) downloads the [car clip](https://raw.githubusercontent.com/TheDenk/cogvideox-controlnet/e21a4a3407eee8f372373fa1593297d7526caeeb/resources/car.mp4) and compares 44 translated frames with the processed input. Mean edge F1 was **0.585047** on one 910B.
