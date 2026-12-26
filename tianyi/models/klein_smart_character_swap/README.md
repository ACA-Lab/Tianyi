# FLUX.2 Klein Smart Character Swap

The BF16 FLUX.2 Klein Base 9B pipeline uses a face crop followed by a separate, unpaired target scene. The adapter weight is 0.85. In the scored run, inference added `jhuangswap ` before the dataset instruction, which itself starts with `jhuangswap,`. The Judge received the original instruction. The scored call used model CPU offload, a CPU generator, 20 inference steps, guidance 3 and 512 × 768 output. The gated base requires accepted Hugging Face access and a logged-in local cache. [Adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-SmartCharacterSwap/tree/459fb03450f1759b3908461d2be7805db83e95a3) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example inputs · [avatar.png](avatar.png) · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/klein_smart_character_swap/run.sh \
  --image /workspace/tianyi/models/klein_smart_character_swap/avatar.png \
          /workspace/tianyi/models/klein_smart_character_swap/mannequin.png \
  --prompt 'Replace the face in the second image with the face from the first image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.rapidata_swap.evaluate --model klein_smart_character_swap
```

The archived base came from ModelScope revision `7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e`. All 22 files used by Diffusers match the pinned Hugging Face snapshot, including the tokenizer, scheduler, VAE, text encoder and transformer.

Run `M001338-edit-02` scored all 50 image pairs on one A100-SXM4-40GB, with a mean of **3.20/5 (0.640)**. The mean includes 24 responses that violated the Judge’s dimension-order instruction. [Photo selection, credit and scoring](../../../evaluation/rapidata_swap/README.md)
