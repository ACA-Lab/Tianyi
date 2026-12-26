# TIMIR low-light enhancement

The Zero-DCE and MIRNet evaluations use the same 50 original low-light photographs from TIMIR v1. The fixed selection uses byte-unique images with both dimensions divisible by four, at most 1792 pixels on either side and at most two million pixels. The runner reads the unchanged JPEG members listed in `samples.json` and verifies their SHA-256. [TIMIR v1, DOI 10.17632/3jhhtc57t5.1](https://data.mendeley.com/datasets/3jhhtc57t5/1)

Varsha Bendre, Yashvardhan Patil, Yash Kadam and Pratham Hupare published *TIMIR (Low Light – Dark Images)* in 2024 under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

ImgEdit Judge compares the source and enhanced output under its **adjust** rubric. The shared instruction is “Enhance this low-light photograph to improve visibility while preserving the depicted content and natural colors.” Seeds 42–91 identify the requests. Both enhancement models take only an image. Each item averages the three Judge ratings and the reported normalized score divides the 50-item mean by five. [Judge and scoring](../imgedit/README.md)

## MetaX C500

[Zero-DCE on C500](../../tianyi/platforms/MUXI_C500/keras_zero_dce/README.md) reads the weights from the published SavedModel. The evaluation uses the fast image processor and runs ImgEdit Judge on the CPU with PyTorch SDPA.

```sh
python3 -m evaluation.timir_lowlight.evaluate_MUXIC500 --model keras_zero_dce
```

[MIRNet on C500](../../tianyi/platforms/MUXI_C500/keras_mirnet/README.md)
enhances the same 50 TIMIR images in FP32. ImgEdit Judge runs in BF16 with
FlashAttention 2 on the C500. The enhancement instruction goes to the Judge
only. The normalized score is the mean of the 50 three-rating averages
divided by five.

```sh
python3 -m evaluation.timir_lowlight.evaluate_MUXIC500 --model keras_mirnet
```
