# DiGIT on MLU590

DiGIT first samples semantic tokens, then decodes them into 256 × 256
RGB images. The two stages use the unconditional 8K checkpoints in
FP16, with top-k 200 and top-p 0.8 respectively. The runner downloads
the [author checkpoints](https://huggingface.co/DAMO-NLP-SG/DiGIT)
and the corresponding tokenizers.

Example input · [digit](../../../models/digit/digit/)

```bash
bash tianyi/platforms/MLU_590/digit/run.sh \
  --input-dir /workspace/tianyi/models/digit/digit --output-dir /outputs/generated
```

The input directory follows the ImageFolder layout. The evaluator downloads the fixed ImageNetV2 split, generates one image per class and reports FID and KID against the separate reference images.

```bash
python3 evaluation/digit_imagenetv2/evaluate_MLU590.py --model digit
```
