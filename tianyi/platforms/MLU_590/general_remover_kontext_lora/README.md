# Kontext General Remover LoRA on MLU590

This LoRA uses FLUX.1 Kontext to remove an object named in a text instruction. The BF16 pipeline takes the full RGB source image and uses 28 steps with guidance 2.5. The base and [author adapter](https://huggingface.co/starsfriday/Kontext-Remover-General-LoRA/tree/c3a545596e31939077bfa7782e71cffdeac8e324) download on first use.

Example input · [castle.jpg](../../../models/general_remover_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/general_remover_kontext_lora/run.sh \
  --image /workspace/tianyi/models/general_remover_kontext_lora/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/output.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model general_remover_kontext_lora
```

Evaluation uses the 50 object-removal instructions and the ImgEdit Judge with its slow image processor. See the [evaluation protocol](../../../../evaluation/imgedit/README.md).
