# Kolors IP-Adapter Plus on MLU590

[IP-Adapter Plus](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-Plus)
combines a reference image with a text prompt. The launcher downloads the
adapter and [Kolors](https://huggingface.co/Kwai-Kolors/Kolors-diffusers)
from Hugging Face.

## Inference

The [author's example](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239/ipadapter)
uses a portrait, an adapter scale of 0.5 and 50 Euler steps at 1024 × 1024
with guidance 5. The VAE decodes in FP32 to avoid overflow.

```sh
mkdir -p outputs
curl -fL https://raw.githubusercontent.com/Kwai-Kolors/Kolors/038818d244ed103056abd10f429729a26af4d239/ipadapter/asset/test_ip.jpg -o outputs/test_ip.jpg
bash tianyi/platforms/MLU_590/kolors_ip_adapter_plus_author/run.sh \
    --image /outputs/test_ip.jpg --prompt '穿着黑色T恤衫，上面中文绿色大字写着“可图”' \
    --seed 66 --output /outputs/kolors.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) pairs each of its first 100 prompts
with the same [portrait](https://raw.githubusercontent.com/Kwai-Kolors/Kolors/038818d244ed103056abd10f429729a26af4d239/ipadapter/asset/test_ip.jpg), using seeds 42–141. The batch
downloads and verifies the reference automatically.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kolors_ip_adapter_plus_author
```
