# LTX-2.3 Dual Character

This image-to-video workflow pins the first frame at strength 0.9 and applies the Dual Character adapter at 0.8 to all 480 target modules. The general-purpose input images measure image-conditioned video quality. They have no dual-character identity labels. [Publisher weights](https://huggingface.co/SyFeee/LTX2.3-Dual-Character-en/tree/23ed3c5f3ea6271ef0eebc4379dfd81931f5505f) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_dual_character/run.sh --image /workspace/tianyi/models/ltx23_dual_character/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/ltx23_dual_character/sample.mp4
```

Run `M001997-i2v15-20261124` scored all 15 videos with 33 frames at 960 × 544 and 24 fps. The mean over 10 VBench dimensions was **0.786937** (33-frame first-frame proxy). [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_dual_character
```
