# VGG19 block5_pool on MLU590

This runner extracts an L2-normalized embedding from the last pooling layer of VGG19. It loads the [released Keras weights](https://huggingface.co/keras-io/VGG19/tree/d7bfb1945320c6826e17024c37ca0954b2ddfa86) and uses the same 128 × 128 bilinear resize and BGR mean subtraction as the A100 runner.

```sh
bash tianyi/platforms/MLU_590/vgg19_block5/run.sh --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

```sh
python3 evaluation/inaturalist_images/evaluate_MLU590.py --model vgg19_block5
```

The benchmark ranks 26 public iNaturalist photos by cosine similarity and reports the rank of each photo's matching species. [Dataset and scoring](../../../../evaluation/inaturalist_images/README.md)
