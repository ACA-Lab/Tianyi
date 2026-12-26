# MagicalMix v2 on Ascend 910B

The [Softer preset](../../../models/magical_mix_v2/config.json) uses [MagicalMix v2](https://huggingface.co/mekabu/MagicalMix_v2), the Pastel VAE and two negative embeddings from Hugging Face. It runs 40 Euler ancestral steps at 512 × 768 and another 30 at 1024 × 1536.

```bash
bash tianyi/platforms/Ascend_910B/magical_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/magical_mix_v2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model magical_mix_v2
```
