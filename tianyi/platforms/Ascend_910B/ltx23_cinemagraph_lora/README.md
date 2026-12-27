# LTX-2.3 Cinemagraph LoRA on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Cinemagraph) and generates 25 silent H.264 frames at 704 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_cinemagraph_lora/run.sh --image /workspace/tianyi/models/ltx23_cinemagraph_lora/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_cinemagraph_lora/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_cinemagraph_lora
```
