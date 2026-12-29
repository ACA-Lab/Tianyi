# VOID on Ascend 910B

The runner downloads [VOID pass 1](https://huggingface.co/netflix/void-model) and [CogVideoX-Fun](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP). Use a directory with a video, quadmask and prompt as in the [lime example](https://github.com/netflix/void-model/tree/e3914f8f551dd4b880661991fd6b28cd1699a97a/sample/lime).

```bash
bash tianyi/platforms/Ascend_910B/void_video_edit/run.sh \
  --input-dir /workspace/tianyi/models/void_video_edit/lime --output-dir /outputs/void/result
```

The [lime evaluation](../../../../evaluation/void_lime/) measured **36.50544 dB** on the retained pixels of 46 frames before encoding. The seed fixes the initial latent. The author pipeline adds unseeded noise to the reference video, so scores can vary.

```bash
python3 -m evaluation.void_lime.evaluate_ascend910b
```
