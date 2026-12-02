# Chilled Remix v2

Generate one image on an A100.

```sh
bash tianyi/models/chilled_remix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chilled_remix/bench.png
```

The archived run loaded `chilled_remix_v2.safetensors` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The bundled VAE, text encoder and UNet ran in FP16. It generated 512 × 512 images using 20 KDPM2AncestralDiscrete steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/sazyou-roukaku/chilled_remix/tree/65baca89a69b349ce6d477e60ba497e718ba0ea1) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model chilled_remix
```

The archived run scored 78/80 for single objects and 10/20 for two objects. The mean category accuracy is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)
