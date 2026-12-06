# FLUX.2 Klein 9B Mannequin on MLU590

Mannequin is a rank-32 image-editing adapter for FLUX.2 Klein 9B. The workflow uses adapter strength 1, the Qwen3 8B FP8 text encoder and the FLUX.2 small decoder. It scales the reference image to one megapixel with nearest-exact interpolation and generates the edit in four Euler steps at CFG 1. [Adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-Mannequin/tree/c909b6ec31ff07dcc58be94e8419df50a480cf8d) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

## Inference

Run from the repository root. Accept access to the base model on Hugging Face and set `HF_TOKEN` for the download. Place the input at `outputs/reference.png`. The command writes the edit to `outputs/mannequin.png`.

```sh
bash tianyi/platforms/MLU_590/flux2_klein_9b_mannequin/run.sh \
  --image /outputs/reference.png --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/mannequin.png
```

## Evaluation

ImgEdit runs 50 fixed edits and scores each result with the original reference and instruction. The archived MLU590 run scored **4.09/5 (0.818)**. [Benchmark and Judge](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_mannequin
```

The run saves the images, raw Judge responses and `metrics.json` under `outputs/flux2_klein_9b_mannequin/imgedit50-mlu590/`.
