# FLUX.1-dev ControlNet Union Pro 2.0 FP8 on MetaX C500

This ControlNet guides FLUX.1-dev generation with the Canny image
provided by the publisher. Both platforms use that same image at
512 × 768, BF16 inference, 30 steps, guidance 3.5, ControlNet strength
0.7 through 80% of sampling and the same CUDA seed.
[ControlNet weights and Canny image](https://huggingface.co/ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8/tree/4d157d774ef491eb878e0b86397dd96a1ca80496) ·
[FLUX.1-dev weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Run from the repository root with the shared C500 image. The launcher
downloads the pinned assets and uses model CPU offloading on C500.

```sh
bash tianyi/platforms/MUXI_C500/flux_union_pro_2_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/flux-controlnet.png
```

The evaluator uses the same 100 GenEval prompts, seeds and Canny image
as A100. Both platforms scored 0.06875.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_union_pro_2_fp8
```
