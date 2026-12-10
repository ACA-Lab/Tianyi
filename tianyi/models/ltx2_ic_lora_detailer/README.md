# LTX-2 IC-LoRA Detailer

The Detailer adapter guides generation with a single reference frame and the 19B FP8 development checkpoint. The active graph applies its 480 target patches once at strength 1.0, then takes 50 Euler steps with CFG 4. The evaluation measures first-frame-conditioned video quality. [Publisher weights](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Detailer/tree/4c385b23dabce40736f37454ef8887f177ce96b0) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_ic_lora_detailer/run.sh --image /workspace/tianyi/models/ltx2_ic_lora_detailer/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_ic_lora_detailer/sample.mp4
```

Run `M001095-i2v15-20261124` scored one 33-frame video per image for all 15 frozen pairs at 576 × 320 and 24 fps. Its VBench-I2V proxy score averaged **0.750871** across ten dimensions. [Dataset and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_ic_lora_detailer
```
