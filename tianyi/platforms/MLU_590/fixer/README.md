# NVIDIA Fixer on MLU590

Fixer removes reconstruction artifacts from rendered RGB images. It runs one BF16 step at timestep 250 with the Cosmos fast tokenizer. It processes a 1024 × 576 patch and returns an image at the input size. [Author code](https://github.com/nv-tlabs/Fixer/tree/b39dfcaf4eeec90dc943b057ff368c16252c6c6e) · [Checkpoint and license](https://huggingface.co/nvidia/Fixer/tree/ca20a25b55baa15dfc557db4c9b99168da8c2e14)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [render.jpg](../../../models/fixer/render.jpg)

```sh
tianyi/platforms/MLU_590/fixer/run.sh \
  --image /workspace/tianyi/models/fixer/render.jpg --output /outputs/fixed.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model fixer
```

The evaluation uses the same 50 source images and Judge instructions as A100. [ImgEdit scoring](../../../../evaluation/imgedit/README.md)
