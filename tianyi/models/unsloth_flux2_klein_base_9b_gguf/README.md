# unsloth FLUX.2-klein-base-9B-GGUF

The scored weights use the **Q4_K_M** quantization. The reference is scaled to one megapixel with nearest-exact interpolation and encoded by the FLUX.2 VAE. The original instruction conditions the Klein UNet. The Flux2 scheduler and output latent use the graph’s recorded dimensions. Euler sampling uses 50 steps, CFG 4 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF/tree/069a5df5ba8b7fe9f3355c8d4800486983ee8eb6) · [Text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/unsloth_flux2_klein_base_9b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_base_9b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model unsloth_flux2_klein_base_9b_gguf
```

Run `M002123-edit-02` scored 50 edits on one A100. The ImgEdit Judge mean was **3.99/5 (0.798)**. The 12 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
