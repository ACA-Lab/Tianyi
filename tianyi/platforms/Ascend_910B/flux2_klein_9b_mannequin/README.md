# FLUX.2 Klein 9B Mannequin on Ascend 910B

Save a photo as `outputs/input.jpg`. The workflow uses [Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) with the [Mannequin LoRA](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-Mannequin).

```bash
bash tianyi/platforms/Ascend_910B/flux2_klein_9b_mannequin/run.sh --image /outputs/input.jpg --prompt 'Turn the person into a studio mannequin.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_klein_9b_mannequin
```
