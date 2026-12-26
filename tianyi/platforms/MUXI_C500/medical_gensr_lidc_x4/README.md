# Medical GenSR LIDC-normal ×4 on MetaX C500

This Real-ESRGAN checkpoint restores a grayscale image at 4× scale. Both platforms use the same 23-block RRDBNet checkpoint and untiled FP16 inference. Accept the checkpoint's access terms on Hugging Face and make the token available as `HF_TOKEN`. [Hugging Face checkpoint](https://huggingface.co/brightside51/IbPRIA2025_Medical_GenSR_Pipeline/tree/9abc37b0ce927cd6f13554034e02a8e17441f448/lidc/normal/train_RealESRGANx4plus_400k_B12G4/models)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [ct-phantom.png](../../../models/medical_gensr_lidc_x4/ct-phantom.png)

```sh
bash tianyi/platforms/MUXI_C500/medical_gensr_lidc_x4/run.sh \
  --image /workspace/tianyi/models/medical_gensr_lidc_x4/ct-phantom.png \
  --output /outputs/restored.png
```

The evaluation uses 100 CT slices with synthetic bicubic degradation. The archived mean PSNR was 23.494489 dB on C500 and 23.485343 dB on A100. [Dataset and scoring](../../../../evaluation/covid_ct_sr/README.md)

```sh
python3 -m evaluation.covid_ct_sr.evaluate_MUXIC500 --model medical_gensr_lidc_x4
```
