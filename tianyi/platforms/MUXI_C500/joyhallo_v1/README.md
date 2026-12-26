# JoyHallo-v1 on MetaX C500

JoyHallo-v1 animates a portrait from Mandarin speech. It renders 512 × 512 video in FP16, following the author configuration of 40 denoising steps, guidance 3.5 and 25 fps. The launcher downloads the [JoyHallo weights][weights] and the associated face, audio and VAE weights.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

Example inputs · [portrait.jpg](../../../models/joyhallo_v1/portrait.jpg) · [mandarin-speech.wav](../../../models/joyhallo_v1/mandarin-speech.wav)

~~~sh
tianyi/platforms/MUXI_C500/joyhallo_v1/run.sh \
  --image /workspace/tianyi/models/joyhallo_v1/portrait.jpg \
  --audio /workspace/tianyi/models/joyhallo_v1/mandarin-speech.wav \
  --output /outputs/talking.mp4
~~~

The [SyncNet evaluation][evaluation] downloads the author's example portrait and audio and scores the complete clip.

~~~sh
python3 -m evaluation.joyhallo_syncnet.evaluate_MUXIC500 --model joyhallo_v1
~~~

[weights]: https://huggingface.co/jdh-algo/JoyHallo-v1/tree/098012a25cebbae69c9adcbf2931830c0be78024
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/joyhallo_syncnet/README.md
