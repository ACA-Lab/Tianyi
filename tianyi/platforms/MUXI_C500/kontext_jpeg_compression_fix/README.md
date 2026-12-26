# Kontext JPEG Compression Fix on MetaX C500

[JPEG Compression Fix](https://huggingface.co/fofr/flux-kontext-dev-jpeg-compression-fix-lora)
is a LoRA for removing compression artifacts with FLUX.1 Kontext. The runner
downloads the LoRA from Hugging Face and the base model from ModelScope.

## Inference

Follow the [C500 setup](../README.md#setup) and place the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

Example input · [castle.jpg](../../../models/kontext_jpeg_compression_fix/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kontext_jpeg_compression_fix/run.sh \
  --image /workspace/tianyi/models/kontext_jpeg_compression_fix/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/result.png
```

The [A100 pipeline](../../../models/kontext_jpeg_compression_fix/config.json)
reads the original RGB image and adds the LoRA trigger to the instruction.
It uses BF16, 20 steps and guidance 3.5 for a 512 × 512 edit.

## Evaluation

ImgEdit downloads 50 source images and their instructions from
[Hugging Face](https://huggingface.co/datasets/sysuyy/ImgEdit).
The Judge scores each edit against the original instruction without
the LoRA trigger. The final score is the mean rating divided by five.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_jpeg_compression_fix
```
