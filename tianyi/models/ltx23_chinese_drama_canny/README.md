# LTX-2.3 Chinese Drama Canny

Example input · [89 edge maps](guides/)

```sh
tianyi/models/ltx23_chinese_drama_canny/run.sh --guides /workspace/tianyi/models/ltx23_chinese_drama_canny/guides \
  --prompt "A man walks along a stone courtyard in natural light." \
  --output /outputs/drama.mp4
```

Pass 89 ordered Canny PNGs at 1280 × 544. The graph runs on one A100, with 20 sampling steps, guidance 4, adapter and guide strength 1.0, distilled adapter strength 0.5 and 25 fps. [Adapter](https://huggingface.co/SyFeee/ltx2.3-chinese-drama-iclora-canny)

See the [walking-clip evaluation](../../../evaluation/ltx_canny_alignment/).
