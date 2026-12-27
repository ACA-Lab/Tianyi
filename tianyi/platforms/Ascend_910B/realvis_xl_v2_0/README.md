# RealVisXL v2.0 on Ascend 910B

The runner downloads [RealVisXL v2.0](https://huggingface.co/SG161222/RealVisXL_V2.0) and the [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). It uses 25 Euler ancestral steps in FP32.

```bash
bash tianyi/platforms/Ascend_910B/realvis_xl_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v2_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model realvis_xl_v2_0
```
