# SiT-ReDi XL/2 on Ascend 910B

[SiT-ReDi](https://huggingface.co/zelaki/SiT-ReDi-XL-2) uses 30 Euler SDE steps and CFG 2.4. The [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) decodes the first four latent channels.

```bash
bash tianyi/platforms/Ascend_910B/sit_redi_xl2/run.sh --class-labels 207 --seed 42 --output-dir /outputs/sit_redi_xl2
```

Score 100 classes against the [ImageNet validation set](../../../../evaluation/imagenet_class_fid/).

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model sit_redi_xl2
```
