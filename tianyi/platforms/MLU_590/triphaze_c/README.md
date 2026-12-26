# TriPhaze C on MLU590

[TriPhaze C](https://huggingface.co/Lucetepolis/TriPhaze/tree/668dea173c3531b3cb73c1d0f0ddce819b80edfa)
is a merged Stable Diffusion 1.5 checkpoint for anime illustrations. The
[shared settings](../../../models/triphaze_c/config.json) use 50 DDIM steps,
guidance 7.5 and an empty negative prompt at 512 × 512.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint from Hugging Face and the SD 1.5
configuration from ModelScope. The text encoder, UNet and VAE run in FP16 on MLU590.

```bash
tianyi/platforms/MLU_590/triphaze_c/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The detector runs on CPU and reports the mean accuracy
of the single-object and two-object categories.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model triphaze_c
```
