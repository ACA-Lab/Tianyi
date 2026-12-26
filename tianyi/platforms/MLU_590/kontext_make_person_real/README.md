# Kontext Make Person Real on MLU590

This FLUX.1 Kontext [dev] LoRA gives portraits and illustrated characters a
photographic look. The runner loads the published BF16 base and adapter and
adds the trigger phrase `make this person look real` to the edit instruction.
It crops the input to 512 × 512 and uses the FlowMatch Euler scheduler for 20
steps at guidance 3.5.
[Model card](https://huggingface.co/fofr/kontext-make-person-real)

## Inference

Example input · [avatar.png](../../../models/kontext_make_person_real/avatar.png)

```bash
tianyi/platforms/MLU_590/kontext_make_person_real/run.sh \
  --image /workspace/tianyi/models/kontext_make_person_real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model kontext_make_person_real
```

The release runner scored 0.678 on the same 50 ImgEdit cases as the A100 run,
which scored 0.698.
