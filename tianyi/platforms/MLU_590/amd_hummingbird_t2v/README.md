# AMD Hummingbird T2V on MLU590

[Hummingbird](https://github.com/AMD-AGI/Hummingbird/tree/cef62066c1d4ddc7475518d5d10a5abb48ddefc2)
is a 0.9B text-to-video model based on T2V-Turbo. The launcher downloads the
[merged checkpoint](https://huggingface.co/amd/AMD-Hummingbird-T2V/tree/0d4146cb16dba6275d60e797644cdea761eee63e)
and loads the weights in FP16. Eight steps at guidance 7.5 produce a
512 × 320 clip with 26 frames at 8 fps.

## Inference

```sh
bash tianyi/platforms/MLU_590/amd_hummingbird_t2v/run.sh --prompt 'A sailboat crosses a lake at sunrise' --seed 42 --output /outputs/sailboat.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 prompts with seeds 42–56
and averages 16 dimensions. The MLU590 runs the three CLIP metrics, encoding
background frames one at a time. The other 13 metrics run on CPU.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model amd_hummingbird_t2v
```
