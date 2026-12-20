# Linum-v2 720p on MLU590

[Linum-v2](https://github.com/Linum-AI/linum-v2) generates 49-frame, 1280 × 720 videos from text at 24 fps. The MLU runner uses the [A100 sampling settings](../../../models/linum_v2_720p/config.json) with 50 steps, guidance 7 and APG rescale 20. It keeps the transformer's weights in FP32 and runs T5 in BF16.

## Inference

The first run downloads the [checkpoint, T5 and VAE](https://huggingface.co/Linum-AI/linum-v2-720p) from Hugging Face. The initial noise uses the shared A100 sine and cosine tables. If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `tianyi/a100-sincos` to the same location under the MLU host's `HF_HOME`.

```sh
bash tianyi/platforms/MLU_590/linum_v2_720p/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/linum.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and averages 16 dimension scores. The three CLIP dimensions run on MLU. The other 13 run on CPU.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model linum_v2_720p
```
