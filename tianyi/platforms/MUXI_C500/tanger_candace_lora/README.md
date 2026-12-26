# Tanger Candace v5 LoRA on MetaX C500

Candace v5 is a character LoRA for Stable Diffusion 1.5. The launcher uses
the [A100 configuration](../../../models/tanger_candace_lora/config.json)
to select `(v5)kandis-000007.safetensors` from
[Tanger's collection](https://huggingface.co/Tanger/LoraByTanger/tree/315b748c3f1be300fd32746450db0662f729ae14).
It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and LoRA
strength 1.0. The text encoder and U-Net use FP16 and the VAE decodes in FP32.

## Inference

From the repository root, build the shared image and set `MUXI_RENDER_DEVICE`
to the assigned render node. The first run downloads the adapter and the
[base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc).

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/tanger_candace_lora/run.sh \
  --prompt 'a watercolor of a castle' --seed 42 --output /outputs/tanger_candace_lora/castle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#metax-c500) uses the first
100 prompts and a CPU generator with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tanger_candace_lora
```
