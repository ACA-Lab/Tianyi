# Bernini-Diffusers on Ascend 910B

[Bernini](https://huggingface.co/ByteDance/Bernini-Diffusers) plans the image in 25 rounds and renders it at 512 × 512 in 50 UniPC steps.

```bash
bash tianyi/platforms/Ascend_910B/bernini_diffusers/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Mean category accuracy on the first 100 [GenEval prompts](../../../../evaluation/geneval/) was **0.6625**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model bernini_diffusers
```
