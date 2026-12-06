# City96 FLUX.1 Lite 8B Alpha Q4_K_S on MetaX C500

City96's Q4_K_S checkpoint runs the FLUX.1 Lite 8B Alpha text-to-image model. C500 uses the A100 ComfyUI workflow with BF16 sampling at 1024 × 1024, 28 Euler steps, the simple schedule, CFG 1 and FLUX guidance 3.5. The first run downloads the pinned [GGUF checkpoint](https://huggingface.co/city96/flux.1-lite-8B-alpha-gguf/tree/cc8c30e11b8c0c076b05249f211e6acd1ff0649c), [text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) and [VAE](https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/blob/5b072540ef86570fecb8249c505f23d5bdeb88cd/split_files/vae/ae.safetensors).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/city96_flux_lite_8b_alpha_q4_k_s/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_flux_lite_8b_alpha_q4_k_s
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. Both accepted runs scored **0.7375**.
