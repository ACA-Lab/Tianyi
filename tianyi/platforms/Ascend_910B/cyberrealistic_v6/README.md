# CyberRealistic V6 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/cyberdelia/CyberRealistic) and [A100 settings](../../../models/cyberrealistic_v6/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cyberrealistic_v6/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberrealistic_v6/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cyberrealistic_v6
```
