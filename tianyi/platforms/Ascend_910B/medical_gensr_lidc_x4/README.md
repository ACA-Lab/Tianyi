# Medical GenSR LIDC-normal ×4 on Ascend 910B

The runner downloads the [LIDC-normal checkpoint](https://huggingface.co/brightside51/IbPRIA2025_Medical_GenSR_Pipeline) and upscales a grayscale image in FP16.

```sh
bash tianyi/platforms/Ascend_910B/medical_gensr_lidc_x4/run.sh --image /workspace/tianyi/models/medical_gensr_lidc_x4/ct-phantom.png --output /outputs/restored.png
```

Measure [PSNR and SSIM](../../../../evaluation/covid_ct_sr/) on 100 slices from [Zenodo](https://doi.org/10.5281/zenodo.20149264).

```sh
python3 -m evaluation.covid_ct_sr.evaluate_ascend910b --model medical_gensr_lidc_x4
```
