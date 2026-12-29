# FlexiAct on Ascend 910B

The first run downloads [CogVideoX-5B I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) and the [FlexiAct adapters](https://huggingface.co/shiyi0408/FlexiAct/tree/4a0e85e700659fc68c94224eaf06d0d05b98e027). This example applies the rotate action to a [still image](../../../models/flexiact/kitchen-00.jpg).

```bash
bash tianyi/platforms/Ascend_910B/flexiact/run.sh \
    --image /workspace/tianyi/models/flexiact/kitchen-00.jpg \
    --prompt 'A yellow toy bulldozer on a table' --seed 42 --output /outputs/rotate.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 image and prompt pairs. The mean over 10 dimensions was **0.820477** on 910B and **0.800133** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model flexiact
```
