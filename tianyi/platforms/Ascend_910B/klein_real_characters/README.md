# FLUX.2 Klein Anything to Real Characters on Ascend 910B

Accept the [Klein 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and sign in to Hugging Face. The runner applies the [LoRA](https://huggingface.co/WarmBloodAban/Flux2_Klein_Anything_to_Real_Characters) at weight 0.8 for eight steps.

```bash
bash tianyi/platforms/Ascend_910B/klein_real_characters/run.sh \
    --image /outputs/input.jpg --prompt 'Give the scene natural lighting.' --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit samples](../../../../evaluation/imgedit/).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_real_characters
```
