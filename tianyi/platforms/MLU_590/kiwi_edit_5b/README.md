# Kiwi-Edit 5B on MLU590

[Kiwi-Edit](https://huggingface.co/linyq/kiwi-edit-5b-instruct-reference-diffusers/tree/2760d8197b6bdb49181bce8cceb2da781568b766) edits a video from a text description. The BF16 pipeline uses 50 steps, guidance 5 and tiled decoding.

## Inference

Save a video as `outputs/input.mp4`. The example edits up to 81 frames, rounding the frame count down to the nearest `4k + 1`. It keeps the input frame rate.

```bash
tianyi/platforms/MLU_590/kiwi_edit_5b/run.sh \
    --video /outputs/input.mp4 --prompt "Apply a watercolor style" \
    --seed 42 --output /outputs/edit.mp4
```

## Evaluation

The evaluator edits 15 [LOVEU-TGVE clips](https://github.com/showlab/loveu-tgve-2023/tree/d75589f29fc240df9b6ea36d6143913300a5ccfa) using the target captions. PickScore compares each of the 695 frames with its caption. Each clip contributes one mean score.

```bash
python3 evaluation/kiwi_loveu/evaluate_MLU590.py --model kiwi_edit_5b
```

Mean PickScore was 19.253478 on MLU590 and 19.243879 on A100.
