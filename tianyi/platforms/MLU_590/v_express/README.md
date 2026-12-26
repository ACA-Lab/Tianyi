# V-Express on MLU590

[V-Express](https://github.com/tencent-ailab/V-Express) animates a portrait from
speech and facial keypoints. The first run fetches the [V-Express weights](https://huggingface.co/tk93/V-Express),
the SD VAE, Wav2Vec2 and InsightFace buffalo_l from Hugging Face.

## Inference

Use a portrait, a mono 16 kHz WAV file and a tensor of facial keypoints. Each frame needs three (x, y) pairs in the 512 × 512 crop, in the order returned by InsightFace for the eyes and nose. The stage 3 pipeline uses those coordinates directly and runs 25 DDIM steps at guidance 3.5.

Example inputs · [portrait.jpg](../../../models/v_express/portrait.jpg) · [sample-speech.wav](../../../models/v_express/sample-speech.wav) · [portrait-keypoints.pth](../../../models/v_express/portrait-keypoints.pth)

```bash
bash tianyi/platforms/MLU_590/v_express/run.sh \
  --reference /workspace/tianyi/models/v_express/portrait.jpg \
  --audio /workspace/tianyi/models/v_express/sample-speech.wav \
  --keypoints /workspace/tianyi/models/v_express/portrait-keypoints.pth --seed 42 \
  --output /outputs/portrait.mp4
```

## Evaluation

The [AVSpeech](../../../../evaluation/avspeech/README.md) test uses 15 clips.
Each clip supplies its own reference frame, speech and keypoints. The score
measures how closely the generated face follows that clip.

```bash
python3 evaluation/avspeech/evaluate_MLU590.py --model v_express
```
