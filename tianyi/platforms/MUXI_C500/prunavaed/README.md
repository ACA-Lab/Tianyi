# PrunaVAED on MetaX C500

PrunaVAED uses a pruned LTX-2.3 video decoder. It reconstructs the first nine frames of a video at 448 × 256 from the encoder's posterior mode, using BF16 without tiling. The script downloads the [published encoder and decoder](https://huggingface.co/PrunaAI/PrunaVAED/tree/4baacd7ef66a6131439542c1f05872afe042e128).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/prunavaed/run.sh \
  --input /outputs/input.mp4 --output /outputs/reconstructed.mp4
```

The [DAVIS evaluation](../../../../evaluation/davis_video_vae/README.md) reports RGB reconstruction PSNR on the 15 fixed clips before encoding the reconstruction to MP4.

```sh
python3 -m evaluation.davis_video_vae.evaluate_MUXIC500 --model prunavaed
```
