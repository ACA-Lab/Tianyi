# LTX-2 LoRA TEAR on Ascend 910B

The runner downloads the [weights](https://huggingface.co/oumoumad/LTX-2-19b-LoRA-TEAR) and generates 65 frames at 512 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_lora_tear/run.sh --image /workspace/tianyi/models/ltx2_lora_tear/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_lora_tear/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx2_lora_tear
```
