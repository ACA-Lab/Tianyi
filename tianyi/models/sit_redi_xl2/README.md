# SiT-ReDi XL/2

Generate a class-conditioned 256 × 256 image with the released EMA checkpoint. The launcher retrieves the author's ReDi implementation. Sampling uses 30 Euler SDE steps, sigma diffusion and CFG 2.4. The SD VAE decodes the first four channels of the final latent. [Checkpoint](https://huggingface.co/zelaki/SiT-ReDi-XL-2/tree/da108b5edb820ef0eed653770b381e0582004b82) · [ReDi source](https://github.com/zelaki/ReDi/tree/58c65a8b8efdd613e8174c2ea924e89c953732ca) · [VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

```sh
bash tianyi/models/sit_redi_xl2/run.sh --class-labels 207 --seed 42 --output-dir /outputs/sit_redi_xl2
python3 evaluation/imagenet_class_fid/evaluate.py --model sit_redi_xl2
```

The single-A100 run generated one image for each of 100 classes, with FID **163.424285** and KID **0.0021262673** against the corresponding ImageNet validation photographs. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)
