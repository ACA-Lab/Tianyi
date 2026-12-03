# Scaled LTXV FP16

Sample 97-frame clips at 768 × 512 and 24 fps with the publisher’s separate FP16 LTXV 0.9.5 transformer and VAE and the FP16 T5-XXL encoder. The one-A100 workflow uses 30 steps, CFG 3 and timed LTX conditioning, then turns the quality-95 animated WebP into H.264 for scoring. [Publisher weights](https://huggingface.co/convertor/scaled-ltxv/tree/77af4c6351d5d301b474a99c165c84f61bb39b35) · [Graph](workflow.json)

```sh
bash tianyi/models/scaled_ltxv_fp16/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/scaled_ltxv_fp16/sample.mp4
```

Run `M000410-t2v-02` decoded all 15 videos. Its 16-dimension VBench proxy score was **0.615354** using one sample per prompt. [Frozen inputs and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model scaled_ltxv_fp16
```
