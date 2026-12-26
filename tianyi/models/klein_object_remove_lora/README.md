# Klein Object Remove LoRA

The LoRA removes a highlighted object and fills its place using the surrounding image. The runner uses FLUX.2 Klein 4B Base in BF16, the author’s converted adapter at weight 1.1, 28 denoising steps and guidance 5. It keeps the input aspect ratio and lets the pipeline align the dimensions to its image grid. [Author's example](https://huggingface.co/fal/flux-2-klein-4B-object-remove-lora/tree/0e3f58790356bf1319b263fc56b333c294b42ff7) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d) · [Sampling defaults](https://fal.ai/models/fal-ai/flux-2/klein/4b/base/edit/lora/api#schema)

## Inference

Example input · [marked-sign.png](marked-sign.png)

```sh
bash tianyi/models/klein_object_remove_lora/run.sh \
    --image /workspace/tianyi/models/klein_object_remove_lora/marked-sign.png --prompt 'Remove the marked sign.' \
    --seed 42 --output /outputs/edited.png
```

## ImgEdit

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_object_remove_lora
```

The Judge scores the fixed 50-image ImgEdit subset using each fixture's original instruction. [Dataset and scoring](../../../evaluation/imgedit/README.md)
