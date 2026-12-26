# Klein 4B Outpaint LoRA on MLU590

Klein Outpaint fills green areas in a reference image. The runner fits the input within 512 × 512, preserves the aspect ratio and uses the resulting size for generation. It uses BF16 weights, 8 steps, guidance 1 and a CPU seed. [Adapter](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora/tree/b11770ac6a3cf9325dcf81742c12b1c4e257880f) · [Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [room-panorama-condition.png](../../../models/klein_outpaint_lora/room-panorama-condition.png)

```sh
bash tianyi/platforms/MLU_590/klein_outpaint_lora/run.sh \
  --image /workspace/tianyi/models/klein_outpaint_lora/room-panorama-condition.png \
  --prompt 'Extend the room on both sides.' \
  --seed 42 --output /outputs/outpaint.png
```

ImgEdit uses 50 source images and sends their original edit instructions to the Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_outpaint_lora
```
