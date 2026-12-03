# FLUX.1-dev ControlNet Union Pro 2.0 FP8

The [Hugging Face release](https://huggingface.co/ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8/tree/4d157d774ef491eb878e0b86397dd96a1ca80496) supplies the stored checkpoint and Canny condition. The launcher fetches the [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope. It uses BF16 with sequential CPU offload, matching the archived A100 run.

```bash
bash tianyi/models/flux_union_pro_2_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model flux_union_pro_2_fp8
```

The archived [GenEval100](../../../evaluation/geneval/) run reused the published Canny map for all prompts at 512 × 768 with 30 steps and guidance scale 3.5. GenEval accepted 11 of 80 single-object images and zero of 20 two-object images, for a mean category accuracy of **0.06875**.
