# LAION CLIP ViT-H/14 on MetaX C500

The [LAION CLIP checkpoint](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) ranks candidate text descriptions for an image. Both launchers use the original FP32 weights and position buffers, with batches of 16 for evaluation.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input image in the output directory.

```sh
bash tianyi/platforms/MUXI_C500/laion_clip_h14/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

The [iNaturalist evaluation](../../../../evaluation/inaturalist_text/README.md) compares 100 flower photos with the same 100 species prompts on both platforms. Both archived runs had tie-averaged image-to-text Recall@1 of 0.39.

```sh
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model laion_clip_h14
```
