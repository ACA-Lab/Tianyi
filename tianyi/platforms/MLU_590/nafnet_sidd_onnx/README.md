# NAFNet SIDD on MLU590

NAFNet removes noise from RGB images. The MLU runner executes the same width-64 FP32 ONNX graph as A100 and saves the denoised image at its original size. It maps the CUDA provider's TF32 setting to the MLU matmul and CNNL backends. [Checkpoint](https://huggingface.co/deepghs/image_restoration/tree/77885239ff28876d6b37dd080ab86aa1de2c49cc)

```sh
bash tianyi/platforms/MLU_590/nafnet_sidd_onnx/run.sh \
    --image /outputs/noisy.png --output /outputs/denoised.png
```

The evaluation selects the same 50 blocks from the SIDD validation LMDB and scores the denoised outputs with the ImgEdit Judge. With the same Judge environment, the 50 A100 and MLU590 outputs scored 0.286 and 0.284. [Dataset and scoring](../../../../evaluation/sidd_denoise/README.md)

```sh
python3 evaluation/sidd_denoise/evaluate_MLU590.py --model nafnet_sidd_onnx
```
