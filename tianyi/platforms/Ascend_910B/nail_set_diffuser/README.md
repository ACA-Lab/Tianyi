# Nail Set Diffuser on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/ringhyacinth/nail-set-diffuser) and [A100 settings](../../../models/nail_set_diffuser/config.json).

```bash
bash tianyi/platforms/Ascend_910B/nail_set_diffuser/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nail_set_diffuser/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nail_set_diffuser
```
