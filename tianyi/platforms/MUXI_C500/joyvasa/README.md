# JoyVASA on MetaX C500

[JoyVASA](https://github.com/jdh-algo/JoyVASA) animates a human or animal
portrait from a speech recording. On C500, the animal landmark detector
uses the authors' PyTorch implementation of XPose attention.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads three sets of weights from
Hugging Face using the [A100 configuration](../../../models/joyvasa/config.json).

- [Chinese HuBERT](https://huggingface.co/TencentGameMate/chinese-hubert-base/tree/fce0375452b1dd6c080ac3248d423d4d037bc831) encodes the speech.
- [JoyVASA](https://huggingface.co/jdh-algo/JoyVASA/tree/b8f13fe9c23679c56f21b1baafb92ed00dc087c3) predicts facial motion.
- [LivePortrait](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47) renders the video.

Example inputs · [portrait.jpg](../../../models/joyvasa/portrait.jpg) · [sample-speech.wav](../../../models/joyvasa/sample-speech.wav)

```bash
bash tianyi/platforms/MUXI_C500/joyvasa/run.sh \
  --image /workspace/tianyi/models/joyvasa/portrait.jpg \
  --audio /workspace/tianyi/models/joyvasa/sample-speech.wav \
  --animation-mode human --seed 42 --output /outputs/avatar.mp4
```

Use `--animation-mode animal` for an animal portrait. To try the authors' speech clip, replace `--audio /workspace/tianyi/models/joyvasa/sample-speech.wav` with `--author-audio`.
## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs the same speech clip with five animal and ten human portraits. Both platforms use FP32, 50 steps, guidance 2.0 and seeds 42–56.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model joyvasa
```
