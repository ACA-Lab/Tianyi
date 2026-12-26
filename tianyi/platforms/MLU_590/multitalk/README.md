# MultiTalk on MLU590

MultiTalk animates a portrait from speech audio.

Example inputs · [portrait.jpg](../../../models/meigen_multitalk/portrait.jpg) · [sample-speech.wav](../../../models/meigen_multitalk/sample-speech.wav)

~~~sh
tianyi/platforms/MLU_590/multitalk/run.sh \
  --image /workspace/tianyi/models/meigen_multitalk/portrait.jpg \
  --audio /workspace/tianyi/models/meigen_multitalk/sample-speech.wav \
  --prompt 'A person speaking to the camera.' \
  --output /outputs/video.mp4
~~~

## Evaluation

~~~sh
python3 evaluation/hdtf_syncnet/evaluate_MLU590.py --model multitalk
~~~

The evaluator generates the paired HDTF clip and scores its lip synchronization with SyncNet.
