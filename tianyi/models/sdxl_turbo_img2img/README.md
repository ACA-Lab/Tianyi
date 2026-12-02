# SDXL-Turbo image-to-image

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_turbo_img2img
```

The A100 runner loads the FP16 component variant with its Euler ancestral discrete scheduler and resizes each RGB source to 512 × 512. The archived image-to-image call requests two steps with strength 0.5, guidance 0.0 and the fixture's CUDA seed. [Model revision](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304)

Archived run `M001909-edit-02` generated and scored all 50 images. Its ImgEdit Judge mean was **2.93/5 (0.586)**. The 19 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
