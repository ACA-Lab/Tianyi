# Kolors IP-Adapter Plus

Generate an image from a reference and a prompt on one A100. The launcher uses the shared CUDA 12.4 image. It downloads the pinned Kolors base and IP-Adapter Plus weights from Hugging Face.

Example input · [reference.jpg](reference.jpg)

```bash
bash tianyi/models/kolors_ip_adapter_plus/run.sh \
  --image /workspace/tianyi/models/kolors_ip_adapter_plus/reference.jpg --prompt "A portrait in a garden." \
  --output /outputs/kolors-ip-adapter.png
```

[Fixed-reference GenEval evaluation](../../../evaluation/kolors_ip_adapter_geneval/) · [Model card and license](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-Plus)
