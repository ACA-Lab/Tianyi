# ContentV-8B on Ascend 910B

The runner downloads [ContentV-8B](https://huggingface.co/ByteDance/ContentV-8B) and generates 49 frames at 768 × 432 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/contentv_8b/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model contentv_8b
```
