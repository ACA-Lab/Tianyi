# SoulX-FlashTalk 14B on MetaX C500

SoulX-FlashTalk animates a portrait from speech. It uses four denoising steps
to generate 416 × 720 video at 25 fps. One C500 runs the author's streaming
pipeline with CPU offload. The launcher downloads the model and its audio
encoder on first use.
[Model weights](https://huggingface.co/Soul-AILab/SoulX-FlashTalk-14B/tree/f3fda6499a6022862cadd39fc41ae63b64706e1b)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your card's render node.

Example inputs · [portrait.jpg](../../../models/soulx_flashtalk/portrait.jpg) · [sample-speech.wav](../../../models/soulx_flashtalk/sample-speech.wav)

~~~sh
bash tianyi/platforms/MUXI_C500/soulx_flashtalk/run.sh \
  --image /workspace/tianyi/models/soulx_flashtalk/portrait.jpg \
  --audio /workspace/tianyi/models/soulx_flashtalk/sample-speech.wav \
  --prompt 'A person is talking.' \
  --seed 42 --output /outputs/talking.mp4
~~~

## Evaluation

Follow the [LibriSpeech SyncNet guide](../../../../evaluation/flashtalk_syncnet/README.md)
to capture the A100 noise, then run the C500 evaluator.

~~~sh
python3 -m evaluation.flashtalk_syncnet.evaluate_MUXIC500
~~~
