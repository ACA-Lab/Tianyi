# LTX-2 LoRA TEAR

The 19B FP8 development checkpoint loads the official distilled adapter on the model and text projection at strength 0.5. TEAR applies 1,152 model patches at strength 1.0. The eight-step Euler ancestral CFG++ workflow uses first-frame strength 0.9 and passes each frozen prompt verbatim. The reported score measures this FP8 adaptation. [Publisher weights](https://huggingface.co/oumoumad/LTX-2-19b-LoRA-TEAR/tree/7cc97ba48620c9aaa245c328c1bd78cd4a88bfb8) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_lora_tear/run.sh --image /workspace/tianyi/models/ltx2_lora_tear/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_lora_tear/sample.mp4
```

Run `M001498-i2v15-20261124` scored one 65-frame video per image for all 15 frozen pairs at 512 × 512 and 24 fps. Its VBench-I2V proxy score averaged **0.740967** across ten dimensions. [Dataset and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_lora_tear
```
