# Anime Detailer XL LoRA

Generate an image on one A100.

```sh
bash tianyi/models/anime_detailer_xl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/anime_detailer_xl_lora/bench.png
```

The evaluation activated the `anime-detailer-xl.safetensors` adapter at scale 1. It used 50 steps, guidance 12 and the EulerAncestralDiscreteScheduler scheduler from the base checkpoint. It generated 1024 × 1024 images with FP16 weights and a CUDA generator. [Published adapter](https://huggingface.co/Linaqruf/anime-detailer-xl-lora/tree/0338a735b6076c636726b8c5701ed79832adfbde) · [Base checkpoint](https://huggingface.co/Linaqruf/animagine-xl-2.0/tree/6591f1e6747818b06e323f3f0ea3afea45edf2c8) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model anime_detailer_xl_lora
```

The archived detector marked 76/80 single-object and 13/20 two-object images correct. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
