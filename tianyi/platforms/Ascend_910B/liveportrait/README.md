# LivePortrait on Ascend 910B

Animate a portrait with a driving video. The runner downloads the [LivePortrait weights](https://huggingface.co/KlingTeam/LivePortrait) and runs face detection on the CPU.

```sh
bash tianyi/platforms/Ascend_910B/liveportrait/run.sh --source /workspace/tianyi/models/liveportrait/portrait.jpg \
    --driving /workspace/tianyi/models/liveportrait/portrait-motion.mp4 --output-dir /outputs/liveportrait
```

The [evaluation](../../../../evaluation/liveportrait/) downloads the authors' source image and motion template, then measures face SSIM on 15 of the 148 frames.

```sh
python3 -m evaluation.liveportrait.evaluate_ascend910b
```
