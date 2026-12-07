# WSI Generator on MLU590

WSI Generator is an unconditional DDPM for 256 × 256 histology patches. The
launcher uses the released FP32 checkpoint, 250 denoising steps and one CPU
random generator per patch. The first seed is 42.
[Checkpoint](https://huggingface.co/kaveh/wsi_generator/tree/6415238fa84cccb59e77104d955bc9d4d817d26d)

```bash
bash tianyi/platforms/MLU_590/wsi_generator/run.sh --count 4 --output-dir /outputs/generated
```

Evaluation compares 10,000 generated patches with the 7,180 patches in
[CRC-VAL-HE-7K][dataset]. The InceptionV3 feature extractor runs on MLU590.
FID and the FP64 KID calculation use the extracted features on the CPU.

```bash
python3 evaluation/wsi_crc_fid/evaluate_MLU590.py --model wsi_generator
```

[dataset]: https://zenodo.org/records/1214456
