# Sulphur 2 Base GGUF I2V on MLU590

[Sulphur 2 Base Q4_K_M](https://huggingface.co/vantagewithai/Sulphur-2-Base-GGUF/tree/b5f8a0caffa2e42e5acfcb4b3bbf4f6572fb580d) animates a reference image and generates the soundtrack with the video. The [A100 workflow](../../../models/sulphur_2_base_gguf_i2v/workflow.json) runs eight Euler ancestral CFG++ steps at LoRA strength 0.7, doubles the latent resolution and refines for three steps at strength 0.5.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and [shared noise tables](../chronoedit_14b/README.md#inference). The first run downloads the [seven pinned files](../../../models/sulphur_2_base_gguf_i2v/config.json) from Hugging Face. On MLU the attention layer restores the quantized queries and keys to FP16 before computing attention.

Example input · [bear.jpg](../../../models/sulphur_2_base_gguf_i2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/sulphur_2_base_gguf_i2v/run.sh \
  --image /workspace/tianyi/models/sulphur_2_base_gguf_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/sulphur_2_base_gguf_i2v/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model sulphur_2_base_gguf_i2v
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) scores 15 clips of 241 frames at 24 fps. The first stage uses seeds 42–56. The refinement stage keeps seed 42 for every clip.
