# unsloth FLUX.2-klein-4B-GGUF

The scored weights use the **Q4_K_M** quantization. The launcher uses the recorded BF16 UNet setting. The reference is scaled to one megapixel with nearest-exact interpolation and encoded by the FLUX.2 VAE. The original instruction conditions the Klein UNet. The Flux2 scheduler and output latent use the graph’s recorded dimensions. Euler sampling uses 4 steps, CFG 1 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/tree/0084d1df98e2e2137fe776d55170bc4792ec1d66) · [Text encoder](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542) · [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/unsloth_flux2_klein_4b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_4b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model unsloth_flux2_klein_4b_gguf
```

Run `M002120-edit-03` generated the 50 edits on one A100. Run `M002120-edit-04` evaluated those same images. The ImgEdit Judge mean was **3.79/5 (0.758)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
