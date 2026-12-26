# MagicTime on MetaX C500

MagicTime generates a time-lapse video from a text prompt. The
[author’s RcnzCartoon preset](https://github.com/PKU-YuanGroup/MagicTime/blob/3b8f6bdad9b02a96da828cde9d242267538faa8b/sample_configs/RcnzCartoon.yaml)
uses 25 DDIM steps and guidance 8.5. The result is a 512 × 512 clip with
16 frames at 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [base model, motion module and adapters](https://huggingface.co/BestWishYsh/MagicTime/tree/41f4d60ff4cd77a8a2b07faf03a28e21320dc099).

```sh
bash tianyi/platforms/MUXI_C500/magictime/run.sh \
  --prompt 'A yellow flower gradually opens.' \
  --seed 42 --output /outputs/flower.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42–56. It scores scene consistency on CPU and the other 15 dimensions
on C500, then averages all 16 scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model magictime
```
