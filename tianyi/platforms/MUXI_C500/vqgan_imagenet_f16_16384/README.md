# DALL-E Mini VQGAN on MetaX C500

This VQGAN encodes a 256 × 256 image as codebook indices and decodes those indices back to an image. The C500 Torch port loads the same [Flax checkpoint](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387) as A100 and uses the same centered RGB crop, Lanczos resize and codebook.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/vqgan_imagenet_f16_16384/castle.jpg)

~~~bash
tianyi/platforms/MUXI_C500/vqgan_imagenet_f16_16384/run.sh \
  --image /workspace/tianyi/models/vqgan_imagenet_f16_16384/castle.jpg \
  --output /outputs/reconstructed.png
~~~

The [ImageNet reconstruction evaluator](../../../../evaluation/imagenet_vq_reconstruction/README.md) runs the same 100 validation images on C500 and computes PSNR, SSIM and paired KID on CPU.

~~~bash
python3 -m evaluation.imagenet_vq_reconstruction.evaluate_MUXIC500
~~~
