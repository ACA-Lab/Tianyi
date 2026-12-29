# Realistic Skin Style on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/shindi/realistic-skin-style/tree/cff2f9ef8f8a830697d4003e8eb570bea7985cc6) and [A100 settings](../../../models/realistic_skin_style/config.json).

```bash
bash tianyi/platforms/Ascend_910B/realistic_skin_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.46875**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model realistic_skin_style
```
