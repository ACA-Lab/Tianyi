# Cornflower v7 on Ascend 910B

The runner downloads [Cornflower v7](https://huggingface.co/Toooajk/Cornflower_v7), six embeddings, the Phantom hypernetwork and the [CLIP encoder](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/text_encoder). The [preset](../../../models/cornflower_v7/config.json) uses 20 DPM2 ancestral steps at 640 × 960.

```bash
bash tianyi/platforms/Ascend_910B/cornflower_v7/run.sh --prompt 'a field of blue flowers at sunset' --seed 42 --output /outputs/cornflower_v7/flowers.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cornflower_v7
```
