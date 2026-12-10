# Lora-Daddy LTX 2.3 Transition

The LoRA runs on LTX 2.3 22B Dev with one A100 and CPU VAE decoding. The workflow generates 33 frames at 576 × 320 and 24 fps with 30 Euler ancestral CFG++ steps and CFG 4. [Checkpoint](https://huggingface.co/Lora-Daddy/LTX2.3-cum-on-face-transition/tree/2ed32d5307c8779858dee932b544efa6bc2c14b0)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_lora_daddy_transition/run.sh --image /workspace/tianyi/models/ltx23_lora_daddy_transition/bear.jpg --prompt 'A bear turns its head toward the river bank.' --seed 42 --output /outputs/bear.mp4
```

The archived A100 run scored **0.7349828414053231** across ten VBench I2V dimensions using 15 frozen general-purpose image and prompt pairs. The camera-motion score was 0 for the five pan-left samples. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_lora_daddy_transition --expected-frames 33
```
