# VideoCoF on Ascend 910B

```sh
bash tianyi/platforms/Ascend_910B/videocof/run.sh \
    --video /workspace/tianyi/models/videocof/mug-motion.mp4 \
    --prompt 'Make the cup blue.' --seed 42 --output-dir /outputs/edited
python3 -m evaluation.videocof.evaluate_ascend910b --model videocof
```

The example downloads [Wan2.1, FusionX and VideoCoF](../../../models/videocof/config.json)
from Hugging Face and writes `outputs/edited/gen_mug-motion.mp4`.
Evaluation takes 25 clips per task from [VideoCoF-Bench](https://huggingface.co/datasets/XiangpengYang/VideoCoF-Bench)
and saves CLIP-T, CLIP-F, Q-edit and DINO scores in `outputs/videocof/metrics.json`.
