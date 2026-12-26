# 10Eros v1.4 INT8 ConvRot on MLU590

[10Eros](https://huggingface.co/CornLogic/10EROS_1.4_Int8_ConvRot/tree/58411c00a3a589ed49434d871f2078b0dd9e9ac3) animates a reference image with LTX-2.3. The Bob DMD checkpoint already includes the DMD LoRA. The [A100 workflow](../../../models/ltx23_10eros_int8_convrot/workflow.json) uses image strength 0.7, Euler ancestral CFG++ and 30 steps at CFG 4.

## Inference

The script downloads the checkpoint, base model and Gemma encoder, then writes a 65-frame MP4 at 576 × 576 and 24 fps.

Example input · [bear.jpg](../../../models/ltx23_10eros_int8_convrot/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx23_10eros_int8_convrot/run.sh \
  --image /workspace/tianyi/models/ltx23_10eros_int8_convrot/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/10eros.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_10eros_int8_convrot
```

The archived 15-clip VBench-I2V run averaged **0.783805** across ten visual dimensions. The audio decoder now allows TF32 convolutions to match A100. Audio quality has not been verified.
