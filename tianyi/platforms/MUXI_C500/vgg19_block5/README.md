# VGG19 block5_pool on MetaX C500

VGG19 extracts an image embedding from its final pooling layer. The inference launcher resizes the input to 128 × 128, applies Keras VGG19 preprocessing, and writes a normalized 8,192-element NumPy array. C500 and A100 load the same published SavedModel. [VGG19 SavedModel](https://huggingface.co/keras-io/VGG19/tree/d7bfb1945320c6826e17024c37ca0954b2ddfa86)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/vgg19_block5/run.sh \
  --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

The [iNaturalist evaluation](../../../../evaluation/inaturalist_images/README.md) ranks each of 26 flower photos against the other 25 by cosine similarity. It reports Recall@1, Recall@5 and mean reciprocal rank.

```sh
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model vgg19_block5
```
