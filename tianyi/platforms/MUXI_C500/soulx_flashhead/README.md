# SoulX-FlashHead 1.3B Lite on MetaX C500

SoulX-FlashHead animates a portrait from speech. The Lite pipeline crops
the face and uses four BF16 denoising steps to produce 512 × 512 video
at 25 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
[FlashHead Lite](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B)
and [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h).

Example inputs · [portrait.jpg](../../../models/soulx_flashhead/portrait.jpg) · [sample-speech.wav](../../../models/soulx_flashhead/sample-speech.wav)

~~~sh
bash tianyi/platforms/MUXI_C500/soulx_flashhead/run.sh \
  --image /workspace/tianyi/models/soulx_flashhead/portrait.jpg \
  --audio /workspace/tianyi/models/soulx_flashhead/sample-speech.wav --seed 42 \
  --output /outputs/talking.mp4
~~~

## Evaluation

To score a saved set of 15 clips, follow the
[TalkVid file layout](../../../../evaluation/talkvid_syncnet/README.md)
and run SyncNet on CPU.

~~~sh
python3 -m evaluation.talkvid_syncnet.evaluate_MUXIC500
~~~
