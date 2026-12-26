# AnyLoRA on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Lykon/AnyLoRA) and [A100 settings](../../../models/lykon_anylora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/lykon_anylora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lykon_anylora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model lykon_anylora
```
