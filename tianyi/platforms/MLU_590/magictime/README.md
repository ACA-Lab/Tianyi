# MagicTime on MLU590

MagicTime generates time-lapse videos from text. This runner uses the author's
[RcnzCartoon preset](https://github.com/PKU-YuanGroup/MagicTime/tree/3b8f6bdad9b02a96da828cde9d242267538faa8b)
with the same [Hugging Face weights](https://huggingface.co/BestWishYsh/MagicTime/tree/41f4d60ff4cd77a8a2b07faf03a28e21320dc099)
as the A100 runner. The preset uses DDIM with 25 steps and guidance 8.5.

Run on one MLU590 using the shared MLU590 image. The runner fetches the pinned
weights and writes a 512 × 512 MP4 with 16 frames at 8 fps.

```bash
bash tianyi/platforms/MLU_590/magictime/run.sh \
    --prompt "A yellow flower gradually opens" --seed 42 --output /outputs/flower.mp4
```

Evaluate the 15 frozen prompts from the
[VBench benchmark](https://github.com/Vchitect/VBench). The evaluator reports
the mean over 16 dimensions.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model magictime
```
