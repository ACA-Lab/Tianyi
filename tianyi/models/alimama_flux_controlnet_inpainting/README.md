# Alimama FLUX.1-dev ControlNet Inpainting Beta

The frozen ImgEdit50 route makes the entire source photograph editable using a white mask at its original size. The author's BF16 FLUX inpainting pipeline uses 30 steps, 1024×1024 output, ControlNet strength 1, guidance 3.5, true guidance 1 and the fixture's CUDA seed. On first use Tianyi fetches the authors’ three Python modules from their fixed GitHub revision and the original base and ControlNet files from ModelScope. The model card lists the FLUX.1 dev non-commercial terms. [Author code](https://github.com/alimama-creative/FLUX-Controlnet-Inpainting/tree/6ea5d92d82c47cc184f4eb545534226c92cb23da) · [ControlNet](https://modelscope.cn/models/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta/files?Revision=943cc83b7fca624d6c9b69abc29a5ee26002357b) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/alimama_flux_controlnet_inpainting/run.sh \
  --image /workspace/tianyi/models/alimama_flux_controlnet_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model alimama_flux_controlnet_inpainting
```

Run `M000101-edit-30` scored all 50 edits. Its ImgEdit Judge mean was **2.47/5 (0.494)**. Thirteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
