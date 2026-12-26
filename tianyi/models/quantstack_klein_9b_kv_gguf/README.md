# QuantStack FLUX.2-Klein-9B-KV-GGUF

The Q6_K checkpoint uses the publisher’s CPU KV cache node. The graph encodes a one-megapixel Lanczos reference and uses the 1024 × 1024 Flux2 schedule, four Euler steps, CFG 1 and CPU-seeded noise. [KV cache implementation](https://github.com/YarvixPA/ComfyUI-YarvixPA/blob/2d87f9d4a66556a8de7596045d427348e2b830ff/nodes/Flux/KV%20Cache/flux_kv_cache_gguf.py) [Model](https://huggingface.co/QuantStack/FLUX.2-Klein-9B-KV-GGUF/tree/f4b7b4b0750b7b5cd112f9cc6e386a2ded10061f) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/quantstack_klein_9b_kv_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_klein_9b_kv_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model quantstack_klein_9b_kv_gguf
```

Run `M001631-edit-01` scored 50 edits on one A100. The ImgEdit Judge mean was **3.86/5 (0.772)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
