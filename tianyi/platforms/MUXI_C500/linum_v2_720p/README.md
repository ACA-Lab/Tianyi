# Linum-v2 720p on MetaX C500

[Linum-v2](https://github.com/Linum-AI/linum-v2/tree/298b1bb9186b5b9ff60331ee44de746734a79075)
turns a text prompt into a 49-frame video at 1280 × 720 and 24 fps.
The [A100 configuration](../../../models/linum_v2_720p/config.json)
uses 50 denoising steps, guidance 7 and APG rescale 20. On C500 the
transformer uses PyTorch attention. The patch projection runs on an
AVX-512 host CPU and rounds to BF16 before adding the bias.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Prepare the
[shared lookup table](../pyramid_flow_sd3/README.md#inference) in
`outputs/a100-trig.npz` for the initial noise. The first run downloads
the [checkpoint and tokenizer](https://huggingface.co/Linum-AI/linum-v2-720p/tree/e125ae2bec02b352d1c55b265a8a34d5b6ca1eac).

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/linum_v2_720p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/README.md)
uses 15 prompts with seeds 42–56. The CPU mean across 16 dimensions was
0.587817 on C500 and 0.585393 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model linum_v2_720p
```
