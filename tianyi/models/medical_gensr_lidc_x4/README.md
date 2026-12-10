# Medical GenSR LIDC-normal x4

The LIDC-normal Real-ESRGAN checkpoint restores a grayscale image at 4× scale. Inference uses the 23-block RRDBNet in FP16 and the author's untiled RealESRGANer preprocessing and output conversion. [Checkpoint](https://huggingface.co/brightside51/IbPRIA2025_Medical_GenSR_Pipeline/tree/9abc37b0ce927cd6f13554034e02a8e17441f448/lidc/normal/train_RealESRGANx4plus_400k_B12G4/models)

Example input · [ct-phantom.png](ct-phantom.png)

The grayscale phantom is synthetic and only serves as an inference input.

```sh
bash tianyi/models/medical_gensr_lidc_x4/run.sh --image /workspace/tianyi/models/medical_gensr_lidc_x4/ct-phantom.png --output /outputs/restored.png
python3 evaluation/covid_ct_sr/evaluate.py --model medical_gensr_lidc_x4
```

On one A100, the recorded 100-slice run scored **23.485343 dB PSNR** and **0.567283 SSIM**. Bicubic upsampling on the same low-resolution images scored 24.702983 dB and 0.689238. [Evaluation](../../../evaluation/covid_ct_sr/README.md)
