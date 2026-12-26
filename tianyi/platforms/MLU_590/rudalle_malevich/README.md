# ruDALL-E Malevich on MLU590

[Malevich](https://huggingface.co/ai-forever/rudalle-Malevich) generates a 512 × 512 image from a text prompt. The v3 transformer samples 1,024 image tokens in FP16. A wavelet VQGAN decodes them in FP32.

## Inference

The first run downloads the checkpoint, tokenizer and VQGAN weights from Hugging Face. The [author's sampler](https://github.com/ai-forever/ru-dalle/tree/0255cec528ad936f54f79962db9b46429e80dad6) uses the same [top-k and top-p settings](../../../models/rudalle_malevich/config.json) as the A100 run. The MLU adapter matches the A100 random draw order for each token.

```sh
bash tianyi/platforms/MLU_590/rudalle_malevich/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rudalle_malevich
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141 for the first 100 prompts and runs the detector on CPU. Both platforms scored **0.025** with 4/80 single-object prompts and 0/20 two-object prompts correct.
