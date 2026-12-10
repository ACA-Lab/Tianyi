# Spectro-2B

Spectro-2B generates a short video from a text prompt. The checkpoint
contains the LTXV denoiser and VideoVAE0 decoder, both loaded in BF16 on
MLU590. A separate FP16 T5-XXL encodes the prompt. The workflow generates
33 frames at 512 × 320 and 8 fps with 30 Euler steps at CFG 3.
[Publisher weights](https://huggingface.co/SVECTOR-CORPORATION/Spectro-2B/tree/350db784fead964737003d4e1719f42fcf9d42e2) ·
[Workflow](../../../models/spectro_2b/workflow.json)

```sh
bash tianyi/platforms/MLU_590/spectro_2b/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

The evaluation uses the same frozen 15-prompt VBench subset and averages
the 16 dimension scores. [VBench inputs and scoring](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model spectro_2b
```
