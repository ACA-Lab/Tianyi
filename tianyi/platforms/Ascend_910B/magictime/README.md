# MagicTime on Ascend 910B

The runner downloads [MagicTime](https://huggingface.co/BestWishYsh/MagicTime) and uses the RcnzCartoon preset to generate a 16-frame time-lapse at 512 × 512 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/magictime/run.sh --prompt "A yellow flower gradually opens" --seed 42 --output /outputs/flower.mp4
```

The 15 [VBench prompts](../../../../evaluation/vbench_t2v/) scored **0.696022** across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model magictime
```
