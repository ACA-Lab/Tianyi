# Evo-Ukiyoe v1 on Ascend 910B

Set `HF_TOKEN` for an account with access to [Japanese SDXL](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl). The runner downloads and merges the [four UNets](../../../models/evo_ukiyoe/config.json) and applies [Sakana AI’s LoRA](https://huggingface.co/SakanaAI/Evo-Ukiyoe-v1).

```bash
bash tianyi/platforms/Ascend_910B/evo_ukiyoe/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model evo_ukiyoe
```
