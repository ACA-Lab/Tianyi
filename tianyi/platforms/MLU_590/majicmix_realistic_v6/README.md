# majicMIX Realistic v6 on MLU590

[majicMIX Realistic v6](https://civitai.com/models/43331?modelVersionId=94640)
is a Stable Diffusion checkpoint for photorealistic images. This runner uses
the [same settings as A100](../../../models/majicmix_realistic_v6/config.json)
to generate 512 × 512 images with 50 Euler steps and guidance 7.5.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the [Diffusers components](https://huggingface.co/digiplay/majicMIX_realistic_v6/tree/9bbbcd21c37659334a0c6229935dcde88b7858b7)
from Hugging Face and loads them in FP16. The CPU generator supplies the initial noise.

```bash
tianyi/platforms/MLU_590/majicmix_realistic_v6/run.sh \
    --prompt 'a sunlit greenhouse with a wooden potting bench, 35mm photo' \
    --seed 42 --output /outputs/greenhouse.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141. The CPU detector scores
80 single-object and 20 two-object prompts. Each category has equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model majicmix_realistic_v6
```
