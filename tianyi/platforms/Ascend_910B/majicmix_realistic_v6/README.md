# majicMIX realistic v6 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/digiplay/majicMIX_realistic_v6) and [A100 settings](../../../models/majicmix_realistic_v6/config.json).

```bash
bash tianyi/platforms/Ascend_910B/majicmix_realistic_v6/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/majicmix_realistic_v6/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model majicmix_realistic_v6
```
