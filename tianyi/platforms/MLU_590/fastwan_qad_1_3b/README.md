# FastWan QAD 1.3B on MLU590

FastWan QAD turns a prompt into an 81-frame video at 832 × 480 and
16 fps. The MLU runs the dense BF16 model and decodes the latents
with FP16 TAEHV.

## Inference

Run from the repository root. The first run downloads the
[FastWan checkpoint](https://huggingface.co/FastVideo/FastWan-QAD-1.3B/tree/621c6aeb900f9f9a2ebb9ea9ed74c0daf31d5e6a)
and [TAEHV weights](https://huggingface.co/lightx2v/Autoencoders/blob/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e/taew2_1.pth).

```bash
bash tianyi/platforms/MLU_590/fastwan_qad_1_3b/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/fastwan_qad_1_3b/swimmer.mp4
```

The [A100 settings](../../../models/fastwan_qad_1_3b/config.json) use three
UniPC steps, shift 3 and guidance 1. FastVideo seeds its
[CPU generator](https://github.com/hao-ai-lab/FastVideo/blob/e90be598e56138af5c82590f0d72f6fa2dfce400/fastvideo/pipelines/stages/input_validation.py#L32-L42)
on both platforms. The MLU runner also solves the 2 × 2 UniPC system
on CPU.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fastwan_qad_1_3b
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips
on CPU. The 16-dimension mean was **0.677339** on MLU590 and **0.675721**
on A100.
