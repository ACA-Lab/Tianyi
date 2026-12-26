# Evt V3 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/haor/Evt_V3) and [A100 settings](../../../models/evt_v3/config.json).

```bash
bash tianyi/platforms/Ascend_910B/evt_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v3/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model evt_v3
```
