# daVinci-MagiHuman FP8 on MLU590

[daVinci-MagiHuman](https://github.com/GAIR-NLP/daVinci-MagiHuman) generates video and
audio from a text prompt. The [distilled FP8 checkpoint](https://huggingface.co/SanDiegoDude/daVinci-MagiHuman-FP8)
makes a four-second clip at 448 × 256, with 101 frames at 25 fps.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from
the repository root. The first run downloads the checkpoint and encoders from
Hugging Face and ModelScope. Both platforms use the [same weights](../../../models/davinci_magihuman_fp8/config.json),
eight DDIM steps and CFG 1.

```sh
bash tianyi/platforms/MLU_590/davinci_magihuman_fp8/run.sh \
    --prompt "Two people talk at a cafe table." --seed 42 --output /outputs/cafe.mp4
```

The text encoder runs on the CPU. The MLU performs the denoising in BF16, with
FP32 attention in blocks of 64 queries. The CPU converts FP8 weights to BF16
before each linear layer.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds
42–56 and reports the mean of 16 video scores. Audio is excluded from scoring.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model davinci_magihuman_fp8
```
