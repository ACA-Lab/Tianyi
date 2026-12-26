# Pola Photo FLUX on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alvdansen/pola-photo-flux) and [A100 settings](../../../models/pola_photo_flux/config.json).

```bash
bash tianyi/platforms/Ascend_910B/pola_photo_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pola_photo_flux/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pola_photo_flux
```
