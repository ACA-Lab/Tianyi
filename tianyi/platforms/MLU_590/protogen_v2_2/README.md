# Protogen v2.2 on MLU590

[Protogen v2.2](https://huggingface.co/darkstorm2150/Protogen_v2.2_Official_Release/tree/043ab2cb4cfab11404b8fa9cd683b12118920c00)
is the anime release of Protogen, a Stable Diffusion 1.5 fine-tune.
The runner uses the VAE and scheduler from the published checkpoint.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/protogen_v2_2/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/protogen_v2_2/run.sh \
    --prompt 'an old railway station on a summer afternoon, anime illustration' \
    --seed 42 --output /outputs/station.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_v2_2
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
