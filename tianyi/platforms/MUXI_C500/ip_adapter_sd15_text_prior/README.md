# IP-Adapter SD1.5 with Kandinsky Text Prior on MetaX C500

Kandinsky 2.2 converts the text prompt into an image embedding. The
ViT-G IP-Adapter uses that embedding to guide SD1.5 while keeping the
adapter's default text prompts. The workflow uses 50 DDIM steps at
512 × 512 and decodes with the FT-MSE VAE in FP32. The shared C500 image
downloads the pinned weights from Hugging Face.
[IP-Adapter release](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729)

```sh
bash tianyi/platforms/MUXI_C500/ip_adapter_sd15_text_prior/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/) runs the same
100 prompts as A100 and scores the images with the shared detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ip_adapter_sd15_text_prior
```
