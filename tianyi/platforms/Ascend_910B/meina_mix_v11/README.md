# MeinaMix v11 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Meina/MeinaMix_V11) and [A100 settings](../../../models/meina_mix_v11/config.json).

```bash
bash tianyi/platforms/Ascend_910B/meina_mix_v11/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/meina_mix_v11/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model meina_mix_v11
```
