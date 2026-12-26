# FLUX.2 Klein Base 4B 360° ERP Outpaint on MLU590

[Nomadoor’s LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora) extends a photo into a 2048 × 1024 panorama. The [A100 projection and settings](../../../models/klein_360_erp_outpaint) put the photo on a green canvas and fill the remaining area in 20 steps with guidance 5 and LoRA strength 0.9.

## Inference

The launcher downloads [Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and the LoRA from Hugging Face. One MLU590 runs denoising and the VAE in BF16. The CPU computes rotary positions and matches A100 rounding in the first 27 text encoder layers.

For a new cache, build the math tables once on A100 and share `$HF_HOME/tianyi/a100-ernie` with the MLU host.

```sh
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

Keep the prompt short. The encoder accepts up to 128 tokens including the panorama instructions and chat template.

Example input · [kitchen-00.jpg](../../../models/klein_360_erp_outpaint/kitchen-00.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_360_erp_outpaint/kitchen-00.jpg \
  --prompt 'Extend the kitchen to either side.' \
  --seed 42 --output /outputs/panorama.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_360_erp_outpaint
```

The evaluator generates 50 panoramas on MLU590 and prints the A100 scoring command. Share the output directory with the A100 host. [ImgEdit Judge](../../../../evaluation/imgedit) compares each panorama with the original photo and instruction.
