# Klein 4B Background Remove LoRA on MLU590

The background removal LoRA runs on BF16 FLUX.2 Klein 4B. It keeps the input's native size and uses eight steps, guidance 1.0 and a CPU seed. The FLUX.2 pipeline chooses the generated image size. [LoRA](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora/tree/ebfee4be9a3e431b4832712a0da43c815d6bb127) · [Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [portrait.jpg](../../../models/klein_background_remove_lora/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_background_remove_lora/run.sh \
  --image /workspace/tianyi/models/klein_background_remove_lora/portrait.jpg \
  --prompt 'Isolate the person from the background.' \
  --seed 42 --output /outputs/foreground.png
```

The evaluation uses the same 50 ImgEdit requests as A100. The Judge uses the original requests and a slow image processor. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_background_remove_lora
```
