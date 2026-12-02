# Radames InstructPix2Pix image-to-image

```sh
python3 evaluation/imgedit/evaluate.py --model radames_instruct_pix2pix
```

The input retains its original dimensions. It is oriented using its EXIF metadata and converted to RGB. The A100 InstructPix2Pix pipeline uses FP16, the Euler ancestral scheduler, 10 steps, text guidance 7.5, image guidance 1.0 and the fixture's CUDA seed. The scored pipeline disabled the safety checker. [Model revision](https://huggingface.co/radames/instruct-pix2pix-img2img/tree/d984c358e5297da5385b7b807d2af7bf7f86aed4)

Archived run `M001670-edit-44` generated and scored all 50 images. Its ImgEdit Judge mean was **2.56/5 (0.512)**. The 11 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
