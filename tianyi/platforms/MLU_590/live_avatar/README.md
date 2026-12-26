# Live-Avatar on MLU590

[Live-Avatar](https://github.com/Alibaba-Quark/LiveAvatar) animates a portrait from speech. The launcher downloads Wan2.2 S2V and the Live-Avatar LoRA from Hugging Face. Four MLU590 cards share the DiT and T5 weights. The last card decodes the video.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md). If the shared cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `$HF_HOME/tianyi/a100-sincos` to the same cache location on the MLU host.

Place the portrait and audio in `outputs/` and save this example as `outputs/requests.json`.

~~~json
{
  "speaker": {
    "prompt": "The speaker faces the camera and speaks calmly.",
    "image": "/outputs/portrait.png",
    "audio": "/outputs/speech.wav",
    "num_clip": 1
  }
}
~~~

~~~sh
MLU_CARDS=0,1,2,3 tianyi/platforms/MLU_590/live_avatar/run.sh \
  --requests /outputs/requests.json --output-dir /outputs/live_avatar
~~~

The example writes `outputs/live_avatar/speaker.mp4`. Each chunk uses 48 frames and four Euler steps.

## StreamEval

~~~sh
MLU_CARDS=0,1,2,3 python3 evaluation/live_avatar_syncnet/evaluate_MLU590.py --model live_avatar
~~~

The evaluator downloads seven portrait and speech pairs, generates clips with seeds 42–48 and runs SyncNet on the first card. It saves confidence and distance in `outputs/live_avatar/metrics.json`. The 10-frame minimum track length matches the A100 evaluation. Treat these scores as exploratory for animated portraits.
