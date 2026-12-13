# Wan2.2 I2V 14B INT8 W8A8 on MLU590

[Wan2.2 I2V](https://huggingface.co/berryber09/Wan2.2-I2V-14B-INT8-W8A8/tree/920a8a302fd73af29b700e9d2008acc23df68b92) animates a still image from a text prompt. The [A100 workflow](../../../models/wan22_i2v_int8_w8a8/workflow.json) runs the high-noise expert for the first 10 UniPC steps and the low-noise expert for the next 10, with CFG 5 and shift 7.

## Inference

Place a JPEG in `outputs/`. The launcher downloads the two INT8 checkpoints, UMT5 and the VAE from Hugging Face. For restricted checkpoints, set `HF_TOKEN` or place authorized copies in `$HF_HOME/wan22-int8-w8a8/<sha256>/<filename>` using the [checkpoint hashes](../../../models/wan22_i2v_int8_w8a8/config.json).

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_int8_w8a8/run.sh --image /outputs/bear.jpg --prompt 'A bear turns toward the river bank.' --seed 42 --output /outputs/bear.mp4
```

The output is a 17-frame MP4 at 320 × 512 and 8 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_int8_w8a8
```

The [VBench I2V](../../../../evaluation/vbench_i2v/README.md) command generates 15 clips on MLU590 and scores ten dimensions on CPU. The archived mean was **0.817392** on MLU590 and **0.794324** on A100.
