# VGG19 block5_pool

TensorFlow resizes the decoded JPEG to 128 × 128 with bilinear interpolation, applies Keras VGG19 preprocessing and runs the released SavedModel on one A100. Its flattened 4 × 4 × 512 block5_pool activation is L2-normalized. The paired flower appeared at rank one for **13/26** photos. [Checkpoint](https://huggingface.co/keras-io/VGG19/tree/d7bfb1945320c6826e17024c37ca0954b2ddfa86) · [iNaturalist evaluation](../../../evaluation/inaturalist_images/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/vgg19_block5/run.sh --image /workspace/tianyi/models/vgg19_block5/orchid.jpg --output /outputs/bench.npy
python3 evaluation/inaturalist_images/evaluate.py --model vgg19_block5
```
