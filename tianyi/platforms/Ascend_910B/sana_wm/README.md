# SANA-WM Bidirectional on Ascend 910B

The runner downloads [SANA-WM](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional) and [Gemma 2 2B IT](https://modelscope.cn/models/LLM-Research/gemma-2-2b-it). It follows the demo camera path and writes eight refined frames at 1280 × 704 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/sana_wm/run.sh --image /workspace/tianyi/models/sana_wm/source.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." --seed 42 --output /outputs/sana-wm.mp4
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) pairs scored 0.748169 on 910B and 0.726766 on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model sana_wm --expected-frames 8
```
