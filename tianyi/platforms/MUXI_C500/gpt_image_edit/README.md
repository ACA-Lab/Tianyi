# GPT-Image-Edit on MetaX C500

GPT-Image-Edit follows a text instruction to edit a source image using a Qwen
vision-language encoder and a FLUX Kontext denoiser. One C500 runs the vision
encoder, text encoders, and denoiser in sequence. The runner uses the same
BF16, 28 steps, guidance 3.5, and aspect-ratio buckets as A100. It downloads
the publisher checkpoint from Hugging Face and the matching Kontext components
from ModelScope. [Author code](https://github.com/wyhlovecpp/GPT-Image-Edit/tree/60eb6c8d37c1b069bb210bfa08085a58496594d2) ·
[Checkpoint](https://huggingface.co/UCSC-VLAA/gpt-image-edit-training/tree/9d4db443c838b0d0fa9e2c61ecc5efa99112a99a)

Example input · [source.jpg](../../../models/gpt_image_edit/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/gpt_image_edit/run.sh \
  --image /workspace/tianyi/models/gpt_image_edit/source.jpg \
  --prompt 'Make the sky golden and keep the castle unchanged.' \
  --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) runs the same 50
images and instructions with seeds 42–91. The accepted scores were 0.732 on
C500 and 0.710 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model gpt_image_edit
```
