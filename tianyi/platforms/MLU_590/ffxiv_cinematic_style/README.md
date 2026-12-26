# FFXIV Cinematic Style v1.1 on MLU590

[FFXIV Cinematic Style](https://huggingface.co/herpritts/FFXIV-Style/tree/e87c980c35f6a9f22eb73d255c92ae8b110ea65f)
is a Stable Diffusion 1.5 model trained on game trailers. The author
recommends adding `xivcine style` to the prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the v1.1 checkpoint, SD 1.5 configuration and
separate CLIP encoder from Hugging Face. The [A100 settings](../../../models/ffxiv_cinematic_style/config.json)
use the checkpoint's VAE, 50 PNDM steps and guidance 7.5. Inference runs
in FP16 on MLU590 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/ffxiv_cinematic_style/run.sh \
    --prompt 'a mountain village at dusk, xivcine style' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ffxiv_cinematic_style
```

[GenEval](../../../../evaluation/geneval/README.md) keeps the first 100
prompts unchanged, without the style phrase. A CPU generator supplies
the initial noise using seeds 42–141. The CPU detector scores the 80
single-object and 20 two-object prompts separately and averages the two accuracies.
