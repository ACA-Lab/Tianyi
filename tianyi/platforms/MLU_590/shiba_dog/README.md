# Shiba Dog on MLU590

Shiba Dog is a Stable Diffusion checkpoint fine-tuned on Shiba Inu images. The MLU590 entry uses the published FP16 components and the A100 benchmark settings of 512 × 512 pixels, 50 PNDM steps and guidance 7.5. A CPU generator supplies the initial noise. [Checkpoint](https://huggingface.co/ashiqabdulkhader/shiba-dog/tree/054df998788d366a9f0f8e674d8f277d422f972c)

## Inference

```sh
tianyi/platforms/MLU_590/shiba_dog/run.sh \
    --prompt 'a photo of a Shiba Inu' --seed 42 --output /outputs/shiba.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shiba_dog
```
