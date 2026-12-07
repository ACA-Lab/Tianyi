# SigLIP SO400M/14 384 on MetaX C500

[SigLIP SO400M/14](https://huggingface.co/google/siglip-so400m-patch14-384) scores image and text pairs. The launcher downloads the published checkpoint and uses FP16, eight images per batch and maximum-length text padding, matching the A100 run.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input image in the output directory.

```sh
bash tianyi/platforms/MUXI_C500/siglip_so400m_384/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

The [iNaturalist evaluation](../../../../evaluation/inaturalist_text/README.md) ranks 100 scientific names against 100 flower photos. Both archived runs had tie-averaged image-to-text Recall@1 of 0.51.

```sh
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model siglip_so400m_384
```
