# Neon EDM FFHQ on Ascend 910B

Generate a 64 × 64 portrait with the [Neon FFHQ checkpoint](https://huggingface.co/sinaalemohammad/Neon).

```bash
bash tianyi/platforms/Ascend_910B/neon_edm_ffhq/run.sh --output-dir /outputs/portraits
```

Evaluate 63 samples against [Wikimedia Commons portraits](../../../../evaluation/commons_event_portraits/references.json).

```bash
python3 -m evaluation.commons_event_portraits.evaluate_ascend910b --model neon_edm_ffhq
```
