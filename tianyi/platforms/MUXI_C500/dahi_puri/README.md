# Dahi Puri on MetaX C500

Dahi Puri is a Stable Diffusion model fine-tuned with DreamBooth on photographs of the Indian snack. Both platforms use the same FP16 checkpoint, 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. The C500 adapter uses eager attention in the text encoder. [Published checkpoint](https://huggingface.co/Ducco/Dahi-Puri/tree/8ab3152d6c54c54dab2f55e7bcaf67ec970f5c65)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dahi_puri/run.sh \
  --prompt 'a photo of ddahi puri on a plate' --seed 42 --output /outputs/dahi-puri.png
```

## Evaluation

Mean category accuracy in the aligned 100-prompt GenEval run was **0.6625** on C500 and **0.64375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dahi_puri
```
