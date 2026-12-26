# Anime Detailer XL LoRA on Ascend 910B

Use the [checkpoint](https://huggingface.co/Linaqruf/animagine-xl-2.0) and [LoRA](https://huggingface.co/Linaqruf/anime-detailer-xl-lora) with the [A100 settings](../../../models/anime_detailer_xl_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/anime_detailer_xl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anime_detailer_xl_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anime_detailer_xl_lora
```
