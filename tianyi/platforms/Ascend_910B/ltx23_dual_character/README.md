# LTX-2.3 Dual Character on Ascend 910B

[Dual Character](https://huggingface.co/SyFeee/LTX2.3-Dual-Character-en) uses [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) and [Gemma](https://huggingface.co/Comfy-Org/ltx-2) to animate the first frame at 960 × 544.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_dual_character/run.sh --image /workspace/tianyi/models/ltx23_dual_character/bear.jpg --prompt 'A bear wades through a stream.' --seed 42 --output /outputs/ltx23_dual_character.mp4
```

The 15 [VBench I2V inputs](../../../../evaluation/vbench_i2v/) test first-frame conditioning. They have no character identity labels.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_dual_character
```
