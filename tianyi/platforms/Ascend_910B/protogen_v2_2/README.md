# Protogen v2.2 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/darkstorm2150/Protogen_v2.2_Official_Release) and [A100 settings](../../../models/protogen_v2_2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/protogen_v2_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_v2_2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model protogen_v2_2
```
