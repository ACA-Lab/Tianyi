# MetaCLIP H/14 on MetaX C500

[MetaCLIP H/14](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b) scores how well a set of candidate texts matches an image. The C500 launcher uses the published FP16 weights and the same tokenizer and image processor as A100.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place an image in the output directory.

```sh
bash tianyi/platforms/MUXI_C500/metaclip_h14/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

The [iNaturalist retrieval evaluation](../../../../evaluation/inaturalist_text/README.md) ranks 100 species prompts against 100 flower photos. With equal scores averaged over possible tied ranks, the archived image-to-text Recall@1 was 0.550 on C500 and 0.555 on A100.

```sh
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model metaclip_h14
```
