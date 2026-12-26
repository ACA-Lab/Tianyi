# LongCat Avatar 1.5 DMD on MLU590

[LongCat Avatar](https://huggingface.co/mlx-community/LongCat-Video-Avatar-1.5-bf16-dmd-merged/tree/e80d3712658fc91e2f2a0a8a3b5d7a6230ca9ab3) animates a portrait from speech. The BF16 model generates 93 frames at 25 fps in eight denoising steps. The first run converts the MLX weights and caches them for later runs.

## Inference

Inference uses cards 0–3 by default. To select another four cards, set `MLU_CARDS=4,5,6,7`.

Example inputs · [portrait.jpg](../../../models/longcat_avatar_mlx/portrait.jpg) · [sample-speech.wav](../../../models/longcat_avatar_mlx/sample-speech.wav)

```bash
tianyi/platforms/MLU_590/longcat_avatar_dmd_merged/run.sh \
  --image /workspace/tianyi/models/longcat_avatar_mlx/portrait.jpg \
  --audio /workspace/tianyi/models/longcat_avatar_mlx/sample-speech.wav \
  --prompt 'A person speaks to the camera.' \
  --seed 42 --output /outputs/avatar.mp4
```

## Evaluation

The evaluator pairs one portrait with 15 [LibriSpeech test-clean](https://www.openslr.org/12/) excerpts. SyncNet compares lip motion with the audio track in each 3.72-second video.

```bash
python3 evaluation/longcat_avatar_syncnet/evaluate_MLU590.py --model longcat_avatar_dmd_merged
```

Mean SyncNet distance (LSE-D) was 8.4933 on MLU590 and 8.3049 on A100. Lower is better.

Reference portrait by Jaramo81, cropped from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
