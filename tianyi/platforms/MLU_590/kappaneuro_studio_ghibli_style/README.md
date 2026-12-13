# Studio Ghibli Style on MLU590

[KappaNeuro’s LoRA](https://huggingface.co/KappaNeuro/studio-ghibli-style/tree/da9711562e9090a3d5cacc0b5c874b81a11f80f3) adds a hand-painted animation style to SDXL 1.0. Include `Studio Ghibli Style` in your prompt to activate it.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. The first run downloads SDXL from ModelScope and the LoRA from Hugging Face. The [A100 settings](../../../models/kappaneuro_studio_ghibli_style/config.json) use FP16, LoRA weight 1.0, 50 Euler steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/kappaneuro_studio_ghibli_style/run.sh \
    --prompt 'Studio Ghibli Style, a hillside village at dusk' --seed 42 --output /outputs/hillside.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts unchanged, without the trigger phrase or a negative prompt. It generates one 512 × 512 image per prompt with CPU seeds 42–141. The images and scores go to `outputs/kappaneuro_studio_ghibli_style/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kappaneuro_studio_ghibli_style
```
