# LTX-2.3 Black Magic

M000703 uses the Black Magic IC-LoRA to recover shadow detail from a 17-frame, 576 × 320 clip. Its single-stage graph uses the LTX-2.3 22B dev checkpoint, distilled LoRA at 0.5, Black Magic at 1 and eight Euler ancestral CFG++ steps at CFG 1 on one A100. The text encoder and VAE run on CPU. [Publisher's model](https://huggingface.co/FuzzPuppy/LTX-2.3-Black-Magic-LoRA) · [Workflow](workflow.json)

Example input · [dark-road.mp4](dark-road.mp4)

```sh
bash tianyi/models/ltx23_black_magic/run.sh --video /workspace/tianyi/models/ltx23_black_magic/dark-road.mp4 --output /outputs/restored.mp4
python3 evaluation/davis_underexposure/evaluate.py --model ltx23_black_magic
```

Five DAVIS clips with synthetic underexposure scored **13.558449 dB** aggregate RGB PSNR and **0.607132** SSIM against their clean references. [Evaluation](../../../evaluation/davis_underexposure)
