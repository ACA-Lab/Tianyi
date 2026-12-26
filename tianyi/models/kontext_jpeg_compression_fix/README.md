# Kontext JPEG Compression Fix

The frozen evaluator supplies the original RGB image directly. The scored protocol does not re-encode it as JPEG. The BF16 FLUX.1 Kontext [dev] pipeline uses model CPU offload, its FlowMatch Euler scheduler, 20 steps and guidance 3.5. It generates 512 × 512 pixels with each fixture's CUDA seed. The model receives `fix the jpeg compression` before each fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fofr/flux-kontext-dev-jpeg-compression-fix-lora/tree/b1851849f3454875b455becf6b55ca7d55b9503e) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kontext_jpeg_compression_fix/run.sh \
  --image /workspace/tianyi/models/kontext_jpeg_compression_fix/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kontext_jpeg_compression_fix
```

Archived run `M000679-edit-2441` generated and scored all 50 images. Its ImgEdit Judge mean was **3.22/5 (0.644)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
