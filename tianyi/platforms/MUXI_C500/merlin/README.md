# Merlin on MetaX C500

[Merlin](https://github.com/StanfordMIMI/Merlin) embeds CT volumes and text in a shared feature space. The C500 launcher uses the [A100 inference code](../../../models/merlin/infer.py) to compare a 224 × 224 × 160 voxel crop with each prompt in FP32.

## Inference

Build the shared image from the repository root, select your card's render node and place a NIfTI volume at `outputs/ct.nii.gz`. The first run downloads the [Merlin checkpoint](https://huggingface.co/stanfordmimi/Merlin) and [Clinical-Longformer tokenizer and configuration](https://huggingface.co/yikuan8/Clinical-Longformer).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/merlin/run.sh --image /outputs/ct.nii.gz \
  --prompt "thoracic vertebrae" --output /outputs/merlin/similarities.json
~~~

The default crop is centered on the resampled volume. Use `--center X Y Z` to select a different center in the RAS voxel grid.

## Evaluation

The [VerSe19 evaluator](../../../../evaluation/verse19_merlin/README.md) uses reference masks to locate each vertebra. It compares four positive and four negative prompts and reports binary F1 over 319 vertebrae from 34 scans.

~~~sh
python3 -m evaluation.verse19_merlin.evaluate_MUXIC500
~~~
