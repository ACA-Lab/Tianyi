# Shakker FLUX Text Poster on MLU590

[Text Poster](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Text-Poster/tree/0be8bb508a393379cc3be31108b4767a925425d3) is a FLUX.1-dev LoRA that creates illustrated posters with large lettering. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The launcher adds `Text poster,` to each prompt. The adapter uses its default strength of 1.0.

```sh
bash tianyi/platforms/MLU_590/shakker_flux_text_poster/run.sh \
    --prompt 'a red bicycle at the seaside' --seed 42 --output /outputs/text_poster.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](../../../models/shakker_flux_text_poster/config.json) for FP16 inference at 1024 × 1024 with 28 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_text_poster
```
