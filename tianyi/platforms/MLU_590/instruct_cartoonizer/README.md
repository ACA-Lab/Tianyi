# Instruction-Tuning SD Cartoonizer on MLU590

[Cartoonizer](https://huggingface.co/instruction-tuning-sd/cartoonizer/tree/94ae1467bb3a3b231cb444ab0acd4295836014f1) is an InstructPix2Pix model fine-tuned for cartoon edits. The runner downloads the pinned checkpoint, resizes the RGB input to 512 × 512 and runs FP16 with 25 Euler ancestral steps, text guidance 7.0 and image guidance 1.5.

## Inference

Place `source.png` in `$PWD/outputs`.

```bash
tianyi/platforms/MLU_590/instruct_cartoonizer/run.sh \
    --image /outputs/source.png --prompt 'Cartoonize the following image.' \
    --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model instruct_cartoonizer
```

The 50 archived ImgEdit cases scored 0.472 on MLU590 and 0.454 on A100.
