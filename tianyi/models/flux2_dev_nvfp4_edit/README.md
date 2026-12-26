# black-forest-labs FLUX.2-dev-NVFP4

The graph loads the mixed NVFP4 FLUX.2 UNet, the FP8 Mistral 3 Small text encoder and the matching VAE. Each original RGB source supplies the reference latent and output dimensions. Euler sampling uses 20 steps, Flux guidance 4 and the fixture’s CPU seed. [Model](https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4/tree/142b87e70bc3006937b7093d89ff287b5f59f071) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7) · [VAE](https://huggingface.co/Comfy-Org/flux2-dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_dev_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_dev_nvfp4_edit
```

Run `M000230-edit-05` generated the 50 edits on one A100. The output hashes match both evaluation runs `M000230-edit-08` and `M000230-edit-09`. The latter supplied the reported score. The ImgEdit Judge mean was **3.95/5 (0.790)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
