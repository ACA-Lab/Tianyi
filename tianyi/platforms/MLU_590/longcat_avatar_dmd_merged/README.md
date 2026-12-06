# LongCat Avatar 1.5 DMD on MLU590

LongCat Avatar animates a portrait from speech. The BF16 DMD checkpoint uses eight denoising steps and four cards. The first run downloads and converts the MLX weights into the shared model cache.

Place `portrait.png` and `speech.wav` in `outputs/`. Use `MLU_CARDS` to select four card indices if needed.

~~~sh
tianyi/platforms/MLU_590/longcat_avatar_dmd_merged/run.sh \
  --image /outputs/portrait.png --audio /outputs/speech.wav \
  --prompt "A person speaking to the camera" --seed 42 --output /outputs/avatar.mp4
python3 evaluation/longcat_avatar_syncnet/evaluate_MLU590.py --model longcat_avatar_dmd_merged
~~~

The evaluation scores 15 LibriSpeech clips with SyncNet and writes `metrics.json` under `outputs/longcat_avatar_dmd_merged/syncnet-mlu590/`. Reference portrait by Jaramo81, cropped from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
