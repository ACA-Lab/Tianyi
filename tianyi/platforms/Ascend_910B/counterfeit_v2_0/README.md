# Counterfeit v2.0 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/gsdf/Counterfeit-V2.0) and [A100 settings](../../../models/counterfeit_v2_0/config.json).

```bash
bash tianyi/platforms/Ascend_910B/counterfeit_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v2_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model counterfeit_v2_0
```
