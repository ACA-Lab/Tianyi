# Replicant v3.0 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/gsdf/Replicant-V3.0) and [A100 settings](../../../models/replicant_v3_0/config.json).

The text encoder runs on the NPU in FP16.

```bash
bash tianyi/platforms/Ascend_910B/replicant_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v3_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model replicant_v3_0
```
