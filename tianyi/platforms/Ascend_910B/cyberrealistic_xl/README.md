# CyberRealistic XL on Ascend 910B

Use the [checkpoint](https://huggingface.co/cyberdelia/CyberRealisticXL) with the [A100 settings](../../../models/cyberrealistic_xl/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cyberrealistic_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberrealistic_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cyberrealistic_xl
```
