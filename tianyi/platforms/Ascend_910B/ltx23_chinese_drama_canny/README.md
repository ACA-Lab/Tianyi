# LTX-2.3 Chinese Drama Canny on Ascend 910B

Put 89 ordered Canny PNGs at 1280 × 544 in `outputs/guides/`. The runner downloads the [Canny adapter](https://huggingface.co/SyFeee/ltx2.3-chinese-drama-iclora-canny) and [base weights](../../../models/ltx23_chinese_drama_canny/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx23_chinese_drama_canny/run.sh --guides /outputs/guides \
  --prompt 'A man walks along a stone courtyard in natural light.' --output /outputs/drama.mp4
```

Measure edge F1 on the [walking clip](../../../../evaluation/ltx_canny_alignment/). The evaluator downloads the video and prepares the guides.

```sh
python3 -m evaluation.ltx_canny_alignment.evaluate_ascend910b
```
