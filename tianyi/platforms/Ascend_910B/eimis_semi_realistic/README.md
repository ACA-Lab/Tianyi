# EimisSemiRealistic v1.0 on Ascend 910B

[EimisSemiRealistic](https://huggingface.co/eimiss/EimisSemiRealistic) generates 896 × 768 images with 20 DPM++ 2S ancestral steps and Karras sigmas.

```bash
bash tianyi/platforms/Ascend_910B/eimis_semi_realistic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/eimis_semi_realistic/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model eimis_semi_realistic
```
