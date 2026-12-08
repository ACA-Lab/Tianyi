# Unsloth FLUX.2 Klein Base 4B Q4_K_M on MLU590

The FLUX.2 Klein Base 4B model uses Q4_K_M transformer weights and BF16 computation. The reference is scaled to one megapixel using nearest-exact interpolation before FLUX.2 VAE encoding. The workflow uses 50 Euler steps, the Flux2 schedule, CFG 4 and a CPU generator seeded for each request. [Checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-base-4B-GGUF/tree/5fd6513800b1f13016fab83600b392a35f29d56d)

Put the source in `outputs` and run from the repository root with the
[shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```bash
tianyi/platforms/MLU_590/unsloth_flux2_klein_base_4b_gguf/run.sh \
  --image /outputs/input.jpg --prompt "Turn the scene into a clay model." \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the 50 benchmark images, runs the model and scores the edits
against the original instructions. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_flux2_klein_base_4b_gguf
```
