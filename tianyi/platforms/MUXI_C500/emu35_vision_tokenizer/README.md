# Emu3.5 VisionTokenizer on MetaX C500

The Emu3.5 vision tokenizer converts an RGB image to discrete visual tokens and decodes the quantized latent to reconstruct the image. The C500 runner uses the same public BAAI checkpoint as A100, with FP32 inference and bicubic resizing to 256 × 256. [Model and checkpoint](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer/tree/a5c45bdb8084763048e094ae124778bfeca7d5ee)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. It saves the reconstruction and token indices in the output directory. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [castle.jpg](../../../models/emu35_vision_tokenizer/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/emu35_vision_tokenizer/run.sh \
  --image /workspace/tianyi/models/emu35_vision_tokenizer/castle.jpg \
  --output /outputs/reconstruction.png
```

The evaluation reconstructs 100 RGB frames from the NYU Depth V2 labeled set and reports mean MSE, PSNR, and SSIM. Archived PSNR was 22.399406 dB on C500 and 22.397154 dB on A100. [Dataset and scoring](../../../../evaluation/nyuv2_reconstruction/README.md)

```sh
python3 -m evaluation.nyuv2_reconstruction.evaluate_MUXIC500 --model emu35_vision_tokenizer
```
