# Pony V7 Base on Ascend 910B

The [Pony V7 Base checkpoint, T5 encoder and VAE](https://huggingface.co/purplesmartai/pony-v7-base) download on first use. ComfyUI loads the AuraFlow checkpoint in FP16 and samples at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/pony_v7_base/run.sh --prompt 'A white horse crossing a stream' --seed 42 --output /outputs/pony.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pony_v7_base
```
