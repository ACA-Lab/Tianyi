# Flax Community DALL-E Mini on Ascend 910B

The runner downloads [BART](https://huggingface.co/flax-community/dalle-mini) and its VQGAN decoder from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/flax_dalle_mini/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model flax_dalle_mini
```

Evaluation uses the first 100 [GenEval prompts](https://github.com/djghosh13/geneval) in batches of 20. JAX samples tokens on CPU. BART and VQGAN run on one NPU.
