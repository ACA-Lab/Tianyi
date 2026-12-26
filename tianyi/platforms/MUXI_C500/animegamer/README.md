# AnimeGamer on MetaX C500

[AnimeGamer](https://huggingface.co/TencentARC/AnimeGamer) turns a first-turn
instruction into an anime clip. The Qiqi language model runs in BF16. Its FP16
video decoder takes 50 steps to produce 17 frames at 720 × 480 and 8 fps.

## Inference

Use the [C500 setup](../README.md#setup). Record the sampler's rounding tables
once on an A100 and copy `outputs/animegamer.npz` to the C500 host's
`outputs/` directory.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.animegamer.capture
```

The [A100 loader](../../../models/animegamer/infer.py) downloads Qiqi from
Hugging Face and Mistral, T5, OpenCLIP and the video VAE from ModelScope.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/animegamer/run.sh \
    --prompt 'Wind moves through a grassy field' --seed 42 --output /outputs/field.mp4
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set and run [VBench](../../../../evaluation/vbench_t2v/MUXI_C500.md#animegamer-on-c500)
on the 15 first-turn prompts. The score is the mean of 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animegamer
```
