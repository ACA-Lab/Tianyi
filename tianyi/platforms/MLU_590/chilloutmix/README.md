# ChilloutMix on MLU590

[ChilloutMix](https://huggingface.co/emilianJR/chilloutmix_NiPrunedFp32Fix/tree/4688d3087e95035d798c2b65cc89eeefcb042906)
is a Stable Diffusion checkpoint for photographic images. This version
uses the Diffusers conversion of [ChilloutMix NiPrunedFp32Fix](https://civitai.com/models/6424/chilloutmix).

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/chilloutmix/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/chilloutmix/run.sh \
    --prompt 'a photograph of a rain-soaked street at dusk, soft reflections in the shop windows' \
    --seed 42 --output /outputs/street.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chilloutmix
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
