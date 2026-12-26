# SoulX-FlashHead Lite on MLU590

FlashHead animates a portrait from speech. The 1.3B Lite checkpoint
uses four BF16 denoising steps, streaming audio embeddings and the
LTX VAE. Output is a 512 × 512 video at 25 fps with AAC audio.
[Model weights](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/59119b6c681230c3eeee157e224ae1941746711e)

Example inputs · [portrait.jpg](../../../models/soulx_flashhead/portrait.jpg) · [sample-speech.wav](../../../models/soulx_flashhead/sample-speech.wav)

```bash
bash tianyi/platforms/MLU_590/soulx_flashhead/run.sh \
  --image /workspace/tianyi/models/soulx_flashhead/portrait.jpg \
  --audio /workspace/tianyi/models/soulx_flashhead/sample-speech.wav --seed 42 \
  --output /outputs/talking.mp4
```

The evaluator uses the first frame and paired audio from 15 TalkVid
test clips. CPU SyncNet measures lip-sync confidence on each generated
clip. [TalkVid dataset](https://huggingface.co/datasets/FreedomIntelligence/TalkVid)

```bash
python3 evaluation/talkvid_syncnet/evaluate_MLU590.py --model soulx_flashhead
```
