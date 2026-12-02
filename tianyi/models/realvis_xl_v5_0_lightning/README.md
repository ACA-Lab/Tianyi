# RealVisXL v5.0 Lightning

Generate an image on one A100.

```sh
bash tianyi/models/realvis_xl_v5_0_lightning/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v5_0_lightning/bench.png
```

The archived run loaded the model in FP16. It generated 1024 × 1024 images with 5 steps, guidance 1.5, a CUDA generator and DPM++ SDE with Karras sigmas. [Published checkpoint](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning/tree/f4454158cedaab9f0688c199561d6c92525f3a85) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v5_0_lightning
```

The archived detector marked 79/80 single-object and 14/20 two-object images correct. The mean category accuracy is **0.84375**. [GenEval protocol](../../../evaluation/geneval/README.md)
