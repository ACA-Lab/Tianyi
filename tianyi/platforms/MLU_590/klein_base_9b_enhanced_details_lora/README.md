# FLUX.2 Klein Base 9B Enhanced Details on MLU590

The [Enhanced Details LoRA](https://huggingface.co/dx8152/Flux2-Klein-9B-Enhanced-Details/tree/f99afe6f7c1f2c8bf41be0562856241cf6ff41a7)
edits a source image with FLUX.2 Klein Base 9B. It uses BF16, 512 × 512
output, 12 steps, guidance 4.0 and the adapter's default scale. Model
components move from CPU memory to the MLU card as they are used.
The runner downloads the pinned base checkpoint from [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e)
and the adapter from Hugging Face.

Example input · [castle.jpg](../../../models/klein_base_9b_enhanced_details_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_base_9b_enhanced_details_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_enhanced_details_lora/castle.jpg \
  --prompt 'Sharpen the outlines of the towers.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit uses 50 original images and their edit instructions. The same
runner generates all 50 images before the Judge scores them.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_base_9b_enhanced_details_lora
```
