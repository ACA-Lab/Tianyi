# Medical GenSR LIDC-normal x4 on MLU590

This Real-ESRGAN checkpoint enlarges grayscale CT slices by four. The MLU runner uses the same FP16 RRDBNet and untiled Real-ESRGAN preprocessing as A100. Set `HF_TOKEN` to an account with access to the checkpoint. [Checkpoint and A100 settings](../../../models/medical_gensr_lidc_x4/README.md)

Example input · [ct-phantom.png](../../../models/medical_gensr_lidc_x4/ct-phantom.png)

```sh
bash tianyi/platforms/MLU_590/medical_gensr_lidc_x4/run.sh \
  --image /workspace/tianyi/models/medical_gensr_lidc_x4/ct-phantom.png \
  --output /outputs/restored.png
```

The evaluation takes 100 slices from Zenodo, downscales each with bicubic interpolation, then compares the restored slice and the bicubic baseline against the source. [Dataset and scoring](../../../../evaluation/covid_ct_sr/README.md)

```sh
python3 evaluation/covid_ct_sr/evaluate_MLU590.py --model medical_gensr_lidc_x4
```
