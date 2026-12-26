# Counterfeit v2.5 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/gsdf/Counterfeit-V2.5) and [A100 settings](../../../models/counterfeit_v2_5/config.json).

```bash
bash tianyi/platforms/Ascend_910B/counterfeit_v2_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v2_5/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model counterfeit_v2_5
```
