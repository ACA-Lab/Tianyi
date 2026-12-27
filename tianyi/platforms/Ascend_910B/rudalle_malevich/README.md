# ruDALL-E Malevich on Ascend 910B

The runner downloads [Malevich v3](https://huggingface.co/ai-forever/rudalle-Malevich), the [tokenizer and DWT decoder](https://huggingface.co/sberbank-ai/rudalle-utils). Each prompt produces one 512 × 512 image.

```sh
bash tianyi/platforms/Ascend_910B/rudalle_malevich/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

[Evaluate the first 100 GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model rudalle_malevich
```
