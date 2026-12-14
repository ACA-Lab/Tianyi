# daVinci-MagiHuman FP8

```bash
tianyi/models/davinci_magihuman_fp8/run.sh \
    --prompt "Two people talk at a cafe table." --seed 42 \
    --output /outputs/cafe.mp4
```

The A100 preset uses the distilled FP8 checkpoint and produces four-second
448 × 256 clips with audio. It dequantizes the linear weights to BF16 for
computation and runs the text encoder on CPU. The launcher downloads the
checkpoints from Hugging Face and ModelScope on first use.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model davinci_magihuman_fp8
```

The archived 15-clip VBench run scored **0.390704918461216**, the mean of 16
dimension scores. The run used eight steps, CFG 1 and 101 frames per clip at 25 fps.

[FP8 checkpoint](https://huggingface.co/SanDiegoDude/daVinci-MagiHuman-FP8) ·
[Upstream code](https://github.com/GAIR-NLP/daVinci-MagiHuman)
