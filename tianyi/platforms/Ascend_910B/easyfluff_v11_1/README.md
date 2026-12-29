# EasyFluff V11.1 on Ascend 910B

The runner loads [EasyFluff V11.1](https://huggingface.co/zatochu/EasyFluff/tree/44fc3bd8c631119ea6f731e624009c62a7f1f99e) with the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and samples a 512 × 512 image in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/easyfluff_v11_1/run.sh --prompt 'a fox reading a book under an oak tree' --seed 42 --output /outputs/easyfluff_v11_1/fox.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model easyfluff_v11_1
```
