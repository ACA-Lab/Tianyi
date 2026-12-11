# AMD Hummingbird T2V on MLU590

[AMD Hummingbird](https://github.com/AMD-AGI/Hummingbird/tree/cef62066c1d4ddc7475518d5d10a5abb48ddefc2) is a 0.9B text-to-video model based on T2V-Turbo. The launcher downloads the [merged checkpoint](https://huggingface.co/amd/AMD-Hummingbird-T2V/tree/0d4146cb16dba6275d60e797644cdea761eee63e) from Hugging Face. Inference uses FP16 and generates 26 frames at 512 × 320 and 8 fps with eight denoising steps.

## Inference

```sh
bash tianyi/platforms/MLU_590/amd_hummingbird_t2v/run.sh --prompt 'A sailboat crosses a lake at sunrise' --seed 42 --output /outputs/sailboat.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model amd_hummingbird_t2v
```

The 15-prompt VBench scores across 16 dimensions were 0.68439 on MLU590 and 0.70647 on A100 with explicitly placed FP16 weights.
