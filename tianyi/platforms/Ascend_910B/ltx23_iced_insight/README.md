# LTX-2.3 ICEdit Insight on Ascend 910B

[ICEdit Insight](https://huggingface.co/joyfox/LTX2.3-ICEdit-Insight) restores 17 frames at 320 × 512 and 24 fps. The runner downloads the [LTX upsampler](https://huggingface.co/Lightricks/LTX-2.3) and [Gemma 3](https://modelscope.cn/models/google/gemma-3-12b-it) as well.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_iced_insight/run.sh --video /workspace/tianyi/models/ltx23_iced_insight/compressed-road.mp4 --prompt "Remove compression artifacts and restore fine detail." --output /outputs/restored.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) repeats each of the 15 input images as a lossless control clip.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_iced_insight
```
