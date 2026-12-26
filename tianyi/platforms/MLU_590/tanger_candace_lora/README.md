# Tanger Candace v5 LoRA on MLU590

[Tanger’s collection](https://huggingface.co/Tanger/LoraByTanger/tree/315b748c3f1be300fd32746450db0662f729ae14) contains several character adapters for Stable Diffusion 1.5. The [A100 configuration](../../../models/tanger_candace_lora/config.json) selects `(v5)kandis-000007.safetensors` for Candace.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. The first run downloads SD 1.5 from ModelScope and the LoRA from Hugging Face. The adapter runs at weight 1.0. Inference uses FP16 with FP32 VAE decoding.

```sh
bash tianyi/platforms/MLU_590/tanger_candace_lora/run.sh \
    --prompt 'a watercolor of a castle' --seed 42 --output /outputs/castle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts unchanged and CPU seeds 42–141. Each image is 512 × 512 with 50 PNDM steps and guidance 7.5. Images and scores go to `outputs/tanger_candace_lora/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model tanger_candace_lora
```
