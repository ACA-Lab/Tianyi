# SoulX-FlashHead 1.3B Lite

Animate a portrait from speech on one A100. The author pipeline crops the face
with MediaPipe and streams its audio embeddings through the four-step BF16
Lite model with an LTX VAE. Output is 512 × 512 at 25 fps with AAC audio.
[Author code](https://github.com/Soul-AILab/SoulX-FlashHead/tree/9bc03de06bb0de82cd6bc477804512ae06144bf2) · [Weights](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/59119b6c681230c3eeee157e224ae1941746711e)

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
bash tianyi/models/soulx_flashhead/run.sh --image /workspace/tianyi/models/soulx_flashhead/portrait.jpg \
    --audio /workspace/tianyi/models/soulx_flashhead/sample-speech.wav --seed 42 --output /outputs/talking.mp4
python3 -m evaluation.talkvid_syncnet.evaluate
```

The archived test used rows 0, 33, …, 462 of TalkVid test, taking the first
video frame and the paired audio decoded to mono 16 kHz. CPU SyncNet v2
scored the longest eligible face track from each generated clip. Mean
confidence was **6.216168** on **15/15** clips and mean minimum embedding
distance was **8.437388**. This is a TalkVid lip-sync diagnostic. The paper
reports results on HDTF and VFHQ.
[TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid/tree/11145b122686d7c4d5f7f9294564dd5b467378a7) · [SyncNet](https://github.com/joonson/syncnet_python/tree/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623)
