# RealVisXL v3.0 Turbo on Ascend 910B

The first run downloads [RealVisXL v3.0 Turbo](https://huggingface.co/SG161222/RealVisXL_V3.0_Turbo).
The preset uses 1024 × 1024, 5 DPM++ SDE Karras steps and guidance 2.

```sh
tianyi/platforms/Ascend_910B/realvis_xl_v3_0_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model realvis_xl_v3_0_turbo
```
