# lllyasviel FLUX.1 Dev Q4_K_S on Ascend 910B

The runner loads the [GGUF checkpoint](https://huggingface.co/lllyasviel/FLUX.1-dev-gguf), [text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) and [FLUX.1 autoencoder](https://huggingface.co/black-forest-labs/FLUX.1-dev). The [workflow](../../../models/lllyasviel_flux_dev_q4_k_s/workflow.json) uses 28 Euler steps at 1024 × 1024.

```sh
bash tianyi/platforms/Ascend_910B/lllyasviel_flux_dev_q4_k_s/run.sh --prompt 'A red canoe on a misty lake' --seed 42 --output /outputs/canoe.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model lllyasviel_flux_dev_q4_k_s
```
