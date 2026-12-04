# MagicTime

Generate time-lapse videos with the [author’s RcnzCartoon preset](https://github.com/PKU-YuanGroup/MagicTime/tree/3b8f6bdad9b02a96da828cde9d242267538faa8b). The runner downloads the pinned base, motion, DreamBooth and Magic adapter weights from [Hugging Face](https://huggingface.co/BestWishYsh/MagicTime). It uses one A100 and writes 512 × 512 video with 16 frames at 8 fps.

```bash
bash tianyi/models/magictime/run.sh \
    --prompt "A yellow flower gradually opens" --seed 42 \
    --output outputs/flower.mp4
```

The archived run decoded all 15 videos and scored **0.718455** across 16 [VBench dimensions](../../../evaluation/vbench_t2v/).

```bash
python3 evaluation/vbench_t2v/evaluate.py --model magictime
```
