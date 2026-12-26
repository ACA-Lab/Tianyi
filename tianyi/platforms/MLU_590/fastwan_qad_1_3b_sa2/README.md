# FastWan QAD 1.3B SA2 on MLU590

FastWan QAD generates video from text using a distilled Wan2.1 transformer.
The MLU590 launcher uses the dense BF16 SDPA settings from the A100 evaluation.
It downloads the QAD checkpoint and the Wan2.1 base encoder and VAE.
[QAD model card](https://huggingface.co/FastVideo/FastWan-QAD-1.3B-SA2)

## Inference

The default saves 17 frames at 832 × 480 and 24 fps. The sampler runs three
steps at guidance 1 and flow shift 3.

```bash
bash tianyi/platforms/MLU_590/fastwan_qad_1_3b_sa2/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The 15 fixed prompts cover the 16 official VBench dimensions.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fastwan_qad_1_3b_sa2
```
