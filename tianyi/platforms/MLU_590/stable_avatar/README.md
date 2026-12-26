# StableAvatar on MLU590

[StableAvatar](https://github.com/Francis-Rings/StableAvatar) animates a reference image using a speech recording and a text prompt. This runner uses the [1.3B square checkpoint](https://huggingface.co/FrancisRing/StableAvatar) and the [A100 sampling settings](../../../models/stable_avatar/config.json).

## Inference

The first run downloads the weights from Hugging Face. The five model components stay on one MLU590. Rotary embeddings use double precision on the CPU.

Example inputs · [portrait.jpg](../../../models/stable_avatar/portrait.jpg) · [sample-speech.wav](../../../models/stable_avatar/sample-speech.wav)

```sh
bash tianyi/platforms/MLU_590/stable_avatar/run.sh \
  --image /workspace/tianyi/models/stable_avatar/portrait.jpg \
  --audio /workspace/tianyi/models/stable_avatar/sample-speech.wav \
  --prompt 'A person speaking to the camera' \
  --output /outputs/avatar.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs 15 reference images and prompts with the first 3.4 seconds of the author's case-1 recording. It scores 85 frames per video at 512 × 512 and 25 fps. The CPU scorer averaged **0.761822** across ten dimensions on MLU590 outputs and **0.761766** on A100 outputs.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stable_avatar
```
