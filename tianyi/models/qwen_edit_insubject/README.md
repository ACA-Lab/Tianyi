# Qwen Image Edit InSubject

The InSubject 0.5 adapter receives the benchmark image and original instruction. Input preparation performs a centered aspect-ratio crop and resize to 512 × 512 with Lanczos. The pipeline uses 50 steps, true CFG 4 and a single-space negative prompt.

Example input · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/qwen_edit_insubject/run.sh \
  --image /workspace/tianyi/models/qwen_edit_insubject/mannequin.png \
  --prompt 'Make the subject wave.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_insubject
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [LoRA revision](https://huggingface.co/peteromallet/Qwen-Image-Edit-InSubject/tree/3d5f8a91cc7b0eaf8eee3648afd58e683b53d117)

Archived run `M001534-edit-28` generated and scored all 50 images. Its ImgEdit Judge mean was **3.92/5 (0.784)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
