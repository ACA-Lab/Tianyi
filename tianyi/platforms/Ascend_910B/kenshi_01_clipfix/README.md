# Kenshi 01 on Ascend 910B

The runner downloads [Kenshi 01](https://huggingface.co/SweetLuna/Kenshi) and the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). Evaluation uses the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
bash tianyi/platforms/Ascend_910B/kenshi_01_clipfix/run.sh --prompt 'a bench under a tree' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model kenshi_01_clipfix
```
