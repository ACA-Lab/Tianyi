# LTX-2.3 ReStyle on MLU590

[ReStyle](https://huggingface.co/Cseti/LTX2.3-22B_ReStyle_IC-LoRA) is an IC-LoRA that applies the style of a reference image to a video. The launcher downloads the adapter, LTX-2.3 checkpoint and Gemma encoder from Hugging Face.

## Inference

Put a four-second clip and a style image in `outputs/`. The container sees this directory as `/outputs`. The first frame supplies the style and the next 96 guide frames come from the clip.

```bash
bash tianyi/platforms/MLU_590/ltx23_restyle/run.sh \
    --video /outputs/clip.mp4 --reference /outputs/style.jpg \
    --prompt "Apply the reference style while preserving subjects and motion." \
    --output /outputs/restyled.mp4
```

## Evaluation

```bash
python3 evaluation/ltx23_restyle/evaluate_MLU590.py --model ltx23_restyle
```

The evaluator pairs 100 [YouTube-VOS](https://youtube-vos.org/dataset/vos/) clips with [WikiArt](https://huggingface.co/datasets/huggan/wikiart) images. Each output has 97 frames at 576 × 320 and 24 fps. VBench measures consistency and motion. DINO and CLIP compare the outputs with their source clips and style references. Scores are written to `outputs/ltx23_restyle/metrics.json`.
