# LogoRedmond

Generate a logo with the original LogoRedmond adapter on SDXL Base 1.0. The recorded A100 run used the adapter at its default scale, Euler sampling in FP16, 50 steps, CFG 7.5 and a CPU noise generator. It used the original prompts at 512 × 512. [LoRA weights](https://huggingface.co/artificialguybr/LogoRedmond-LogoLoraForSDXL/tree/7d0361f0d4cd5d23bbfca3e835e195cd343e25ee)

```sh
bash tianyi/models/logo_redmond/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/logo_redmond/bench.png
python3 evaluation/geneval/evaluate.py --model logo_redmond
```

On the first 100 GenEval prompts, 42 of 80 single-object images and 3 of 20 two-object images passed. The mean of the two category accuracies was **0.3375**. [GenEval protocol](../../../evaluation/geneval)
