# Knollingcase on MLU590

[Knollingcase](https://huggingface.co/Aybeeceedee/knollingcase/tree/4b09f89753c1dcf0fbe1d47d53b68a54388a9bc0)
illustrates objects arranged in a display case. Include `knollingcase` in
the prompt and list the objects you want inside.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/knollingcase/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/knollingcase/run.sh \
    --prompt 'knollingcase, a vintage camera, lenses and rolls of film' \
    --seed 42 --output /outputs/camera.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model knollingcase
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
