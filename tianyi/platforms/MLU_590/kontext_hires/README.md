# Kontext HiRes on MLU590

Kontext HiRes adapts FLUX.1 Kontext Dev to refine details in a reference
image. The input is fitted to 512 × 512 with Lanczos resampling, then edited
in BF16 with 20 steps and guidance 3.5.
[Adapter](https://huggingface.co/chflame163/kontext_hires/tree/ecd382dba227d813105889c7a4ec9d628360b226)

## Inference

Example input · [castle.jpg](../../../models/kontext_hires/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/kontext_hires/run.sh \
  --image /workspace/tianyi/models/kontext_hires/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/refined.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model kontext_hires
```

The evaluator downloads the 50 ImgEdit source images and instructions. The
ImgEdit Judge scores each edit against its original input and instruction.
