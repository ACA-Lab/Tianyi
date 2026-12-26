# Krea 2 Outfit Transfer

The first image supplies the person and the second supplies an unpaired garment. The original A100 run used the full BF16/F32 Krea 2 Turbo base, the Ostris reference-edit pipeline, the outfit LoRA and a full Qwen3-VL processor. The VAE combines the Krea configuration with the original Qwen-Image weights. The converter exports Krea’s tokenizer to the five frozen Qwen2 BPE files. Accept the Krea base terms and configure Hugging Face access before the first run. [Adapter](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer/tree/827dab8588b6cb261cf9ae580c417bc068740b7f) · [Krea base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7) · [Ostris pipeline](https://huggingface.co/ostris/Krea2OstrisEdit/tree/f7c8fb245171282be356f9fb00e9710dc1830042) · [VAE](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6/vae)

Example inputs · [avatar-person.jpg](avatar-person.jpg) · [example-shirt.png](example-shirt.png)

```sh
bash tianyi/models/krea2_outfit_transfer/run.sh \
  --image /workspace/tianyi/models/krea2_outfit_transfer/avatar-person.jpg \
          /workspace/tianyi/models/krea2_outfit_transfer/example-shirt.png \
  --prompt 'Dress the person in the reference shirt.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate --model krea2_outfit_transfer
```

The archived pipeline prepended `edit, outfit, clothes ` to the generation instruction. The Judge read the dataset instruction and saw the person, garment and generated image in that order. Sampling used model CPU offload, CPU seeds 42–91, eight steps, guidance 0, reference encoding in the prompt and 768 × 1152 output.

Run `M000108-edit-236` scored 50 VITON-HD pairs on one A100-SXM4-40GB. The mean was **3.19/5 (0.638)**, including 36 Judge responses that violated the dimension-order instruction. [VITON-HD data and terms](../../../evaluation/viton_hd_edit/README.md)
