# Illustrious EyeSize Slider

The EyeSize LoRA runs on the Illustrious checkpoint used in the archived A100 evaluation. The UNet and FP32 VAE share the first card, with one text encoder on each of the other two cards. [EyeSize LoRA](https://huggingface.co/Emanon14/LoRA/tree/384e752dea5260b8b52c3b455a7a05141f9f1365) · [Illustrious checkpoint](https://huggingface.co/calcuis/illustrious/tree/869ad890d195b199a875a3db8951705ae61cb69e)

```sh
GPU_ID=0,1,2 bash tianyi/models/illustrious_eye_size/run.sh --prompt 'a portrait in soft daylight' --output /outputs/illustrious_eye_size/portrait.png
```

```sh
GPU_ID=0,1,2 python3 evaluation/geneval/evaluate.py --model illustrious_eye_size
```

The archived GenEval100 run scored **0.50625** with the slider at 0.8, 512 × 512 output, 50 Euler steps, guidance 7.5 and CPU seeds 42–141. The score measures prompt adherence for this one slider in the collection. [GenEval protocol](../../../evaluation/geneval/README.md)
