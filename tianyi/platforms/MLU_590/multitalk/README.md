# MultiTalk on MLU590

MultiTalk animates a portrait from speech audio.

~~~sh
tianyi/platforms/MLU_590/multitalk/run.sh \
  --image /outputs/portrait.png --audio /outputs/speech.wav \
  --prompt "A person speaking to camera" --output /outputs/video.mp4
python3 evaluation/hdtf_syncnet/evaluate_MLU590.py --model multitalk
~~~

The evaluator generates the paired HDTF clip and scores its lip synchronization with SyncNet.

Place the portrait and speech clip under `outputs/`.
