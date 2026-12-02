# FFXIV Cinematic Style v1.1

Generate an image on one A100.

```sh
bash tianyi/models/ffxiv_cinematic_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ffxiv_cinematic_style/bench.png
```

The archived run selected the author's v1.1 checkpoint `xivcine-style-1-1.ckpt`, its embedded VAE and an external CLIP text encoder and tokenizer. It generated 512 × 512 images in FP16 with 50 PNDM steps, guidance 7.5 and a seeded CPU generator. [Model checkpoint](https://huggingface.co/herpritts/FFXIV-Style/tree/e87c980c35f6a9f22eb73d255c92ae8b110ea65f) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model ffxiv_cinematic_style
```

The original detector recorded 79/80 for single objects and 7/20 for two objects, for a mean category accuracy of **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
