# CATVTON-FLUX Beta on MLU590

CATVTON-FLUX Beta transfers a reference garment to a person using an agnostic mask. It uses the author's BF16 transformer with FLUX.1 Fill and returns the person crop from a 1152 × 768 canvas. The launcher downloads the pinned checkpoints from Hugging Face. The FLUX.1 Fill base requires accepted access on Hugging Face. [CATVTON checkpoint](https://huggingface.co/xiaozaa/catvton-flux-beta/tree/4088ab884c686e07396d1eb12cf10bf0facb65e0) · [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

Put the person, mask, and garment files in `outputs/` and pass them in that order.

```bash
bash tianyi/platforms/MLU_590/catvton_flux_beta/run.sh \
    --image /outputs/person.jpg /outputs/mask.png /outputs/garment.jpg \
    --seed 42 --output /outputs/tryon.png
```

```bash
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model catvton_flux_beta
```

Evaluation downloads 50 unpaired VITON-HD inputs and uses the same 30 denoising steps, guidance 30, and 576 × 768 crop as the A100 run. The ImgEdit Judge receives all three source images and the generated crop.
