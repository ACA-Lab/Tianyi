# DiGIT

DiGIT generates a 256 × 256 image in two stages from an input image. Put the inputs in ImageFolder class directories. The weights, codebook and decoder are fetched at runtime from their published sources. [Model release](https://huggingface.co/DAMO-NLP-SG/DiGIT)

Example input · [digit](digit/)

```bash
tianyi/models/digit/run.sh --input-dir /workspace/tianyi/models/digit/digit --output-dir outputs/digit
```

The CUDA 12.4 launcher uses one A100 by default. Set `GPU_ID=0,1,2` to run the stage shards concurrently. The generator uses seed `42 + sample index` in both stages.

```bash
python3 -m evaluation.digit_imagenetv2.evaluate
```

The benchmark uses the first and second filename in each ImageNetV2 matched-frequency class as input and independent reference, respectively. The archived 1,000-image result was FID 65.20946226471587 and KID 0.0026335958556535075.
