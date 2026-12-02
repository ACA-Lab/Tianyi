# Uncanny Valley

Generate one image on an A100.

```sh
bash tianyi/models/uncanny_valley/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/uncanny_valley/bench.png
```

The archived run loaded `Uncanny Valley.safetensors` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The archive loaded the checkpoint in FP16 and promoted its bundled VAE to FP32 for decoding. It generated 512 × 512 images using 50 DDIM steps, guidance 7.5 and a seeded CPU generator. [Model checkpoint](https://huggingface.co/deadman44/Miscellaneous_test_models/tree/65ee447716859833f7d8c6d67298b7a03700953f) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model uncanny_valley
```

The archived run scored 79/80 for single objects and 9/20 for two objects. The mean category accuracy is **0.71875**. [GenEval protocol](../../../evaluation/geneval/README.md)
