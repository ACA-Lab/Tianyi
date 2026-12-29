# ChilloutMix (windwhinny) on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/windwhinny/chilloutmix/tree/e0bf5daebbfb76e757baaf4ce88e0c1cc4df7525) and [A100 settings](../../../models/chilloutmix_windwhinny/config.json).

```bash
bash tianyi/platforms/Ascend_910B/chilloutmix_windwhinny/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.74375**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model chilloutmix_windwhinny
```
