# ThisPerson on MetaX C500

ThisPerson is a Qwen Image Edit 2509 LoRA for retaining a person's identity while editing a photo. The C500 launcher shares the A100 BF16 pipeline with sequential CPU offload and uses the adapter at weight 0.8. Both platforms resize the RGB input to 512 × 512 and use 12 FlowMatch Euler steps, true guidance 4.0, and a seeded CPU generator. [Published adapter](https://huggingface.co/AmirKerr/ThisPerson/tree/dcc50b7687ff3a2b967ad50348e4779f9f0dfc8a)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the base model and adapter from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/qwen_edit_thisperson/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_thisperson/run.sh \
  --image /workspace/tianyi/models/qwen_edit_thisperson/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit uses 50 source images and editing instructions on both platforms. In the acceptance runs, the same judge scored the C500 images **3.64/5** and the A100 images **3.50/5**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_thisperson --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_thisperson --phase generate
```

Share or copy `outputs/qwen_edit_thisperson/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_thisperson --phase score --a100-judge
```
