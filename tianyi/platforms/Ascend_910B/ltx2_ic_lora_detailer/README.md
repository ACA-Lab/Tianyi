# LTX-2 IC-LoRA Detailer on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Detailer) and generates 33 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_ic_lora_detailer/run.sh --image /workspace/tianyi/models/ltx2_ic_lora_detailer/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_ic_lora_detailer/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx2_ic_lora_detailer
```
