# Zipatrious XL v1.0b on Ascend 910B

Use the [checkpoint](https://huggingface.co/deadman44/SDXL_Photoreal_Merged_Models) with the [A100 settings](../../../models/zipatrious_xl_v1_0b/config.json).

```bash
bash tianyi/platforms/Ascend_910B/zipatrious_xl_v1_0b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/zipatrious_xl_v1_0b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model zipatrious_xl_v1_0b
```
