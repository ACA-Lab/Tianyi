# CLIP ViT-L/14 on MetaX C500

CLIP ViT-L/14 ranks text descriptions by how well they match an image. The C500 launcher uses the same FP32 checkpoint and preprocessing as A100. [OpenAI checkpoint](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input image in the directory mounted at `/outputs`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/clip_vit_l14/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

The evaluation compares 100 iNaturalist flower photos against 100 scientific-name prompts. Both platforms process batches of 16 images and resolve tied scores in fixture order. Image-to-text Recall@1 was 0.45 on A100 and in the single-card C500 retest. [Dataset and evaluation](../../../../evaluation/inaturalist_text/README.md)

```sh
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model clip_vit_l14
```
