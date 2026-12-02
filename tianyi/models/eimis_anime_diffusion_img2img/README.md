# EimisAnimeDiffusion 1.0v image-to-image

```sh
python3 evaluation/imgedit/evaluate.py --model eimis_anime_diffusion_img2img
```

The archived ImgEdit50 run used the Diffusers components of the EimisAnimeDiffusion 1.0v release and its PNDM scheduler. The FP16 SD 1.5 pipeline resizes each source to 768 × 512 and samples with 50 requested steps, strength 0.75, guidance 7.5 and each fixture's CUDA seed. The scored configuration disabled the safety checker. [Model revision](https://huggingface.co/eimiss/EimisAnimeDiffusion_1.0v/tree/e0ff075fad646119bbbdb8c2d5f6fbb41f5c34a8)

Archived run `M000576-edit-02` generated and scored all 50 images. The ImgEdit Judge mean was **2.44/5 (0.488)**. Eleven responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
