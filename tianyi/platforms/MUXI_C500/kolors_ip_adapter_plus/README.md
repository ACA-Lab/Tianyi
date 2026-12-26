# Kolors IP-Adapter Plus on MetaX C500

Kolors IP-Adapter Plus uses a reference image to guide the appearance of
the subject while the prompt describes the scene. The first run downloads
[Kolors](https://huggingface.co/Kwai-Kolors/Kolors-diffusers/tree/7e091c75199e910a26cd1b51ed52c28de5db3711)
and the [IP-Adapter weights](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-Plus/tree/4bfeac623f33f572ea22b903d4c7944dc0788f5c).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node.

Example input · [reference.jpg](../../../models/kolors_ip_adapter_plus/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kolors_ip_adapter_plus/run.sh \
  --image /workspace/tianyi/models/kolors_ip_adapter_plus/reference.jpg \
  --prompt '穿着黑色T恤衫，上面中文绿色大字写着“可图”' \
  --seed 66 --output /outputs/portrait.png
```

The [author's example](https://github.com/Kwai-Kolors/Kolors/blob/038818d244ed103056abd10f429729a26af4d239/ipadapter/sample_ipadapter_plus.py)
uses 1024 × 1024 output, 50 Euler steps, guidance 5 and IP-Adapter
scale 0.5. Both platforms pass the input portrait to CLIP and use
a seeded CPU generator and FP16 inference with FP32 VAE decoding.

## Evaluation

[GenEval](../../../../evaluation/kolors_ip_adapter_geneval/README.md)
downloads the [author's portrait](https://raw.githubusercontent.com/Kwai-Kolors/Kolors/038818d244ed103056abd10f429729a26af4d239/ipadapter/asset/test_ip.jpg)
for all 553 prompts with seeds 42–594.

```sh
python3 -m evaluation.kolors_ip_adapter_geneval.evaluate_MUXIC500
```

Images and scores go to `outputs/kolors_ip_adapter_plus/geneval553_muxic500/`.
Use `--score-only` to evaluate images already in that directory.
