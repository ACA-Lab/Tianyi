# GPT-Image-Edit

Edit a reference image with the publisher's Qwen vision-language encoder and
FLUX Kontext denoiser. The shared CUDA 12.4 image runs the vision-language
model, the two text encoders, and FLUX with its VAE on three A100s. The
launcher downloads the publisher checkpoint from Hugging Face and the
matching Kontext components from ModelScope.

Example input · [source.jpg](source.jpg)

```bash
GPU_ID=0,1,2 bash tianyi/models/gpt_image_edit/run.sh \
    --image /workspace/tianyi/models/gpt_image_edit/source.jpg --prompt "Make the sky golden and keep the castle unchanged." \
    --seed 42 --output outputs/edited.png
```

```bash
GPU_ID=0,1,2 python3 -m evaluation.imgedit.evaluate --model gpt_image_edit
```

The archived mean over 50 ImgEdit samples was **3.55 / 5 = 0.71**. Inference
uses BF16, 28 steps, guidance 3.5 and the publisher's aspect-ratio buckets.
[Author code](https://github.com/wyhlovecpp/GPT-Image-Edit/tree/60eb6c8d37c1b069bb210bfa08085a58496594d2) · [Checkpoint](https://huggingface.co/UCSC-VLAA/gpt-image-edit-training/tree/9d4db443c838b0d0fa9e2c61ecc5efa99112a99a)
