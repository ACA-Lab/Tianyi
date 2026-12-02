# NeverEnding Dream 1.22

Generate one image on an A100.

```sh
bash tianyi/models/never_ending_dream_1_22/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/never_ending_dream_1_22/bench.png
```

The archived run loaded `NeverEndingDream_1.22_BakedVae_fp16.safetensors` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The bundled VAE, text encoder and UNet ran in FP16. It generated 512 × 512 images using 20 PNDM steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/Lykon/NeverEnding-Dream/tree/239d0482dc703082d1b2b1a7b6051790ecd6d28c) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model never_ending_dream_1_22
```

The archived run scored 80/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.775**. [GenEval protocol](../../../evaluation/geneval/README.md)
