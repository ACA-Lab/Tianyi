# CFM CIFAR-10 32 on MetaX C500

CFM CIFAR-10 32 generates 32 × 32 color images without text prompts or class labels. Both platforms load the same FP32 U-Net and FlowMatch Euler scheduler, run 1,000 steps per image, and seed the generator on the accelerator. [Published checkpoint](https://huggingface.co/FrankCCCCC/cfm-cifar10-32/tree/b3f30358497e11ce5011c00614c9b0521262f51c)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the weights and writes numbered PNGs to the output directory.

```sh
bash tianyi/platforms/MUXI_C500/cfm_cifar10_32/run.sh --seed 42 --count 1 --output-dir /outputs/cfm
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images, from seeds 42 through 141, with the first 100 test images in each CIFAR-10 class. Both platforms use their accelerator for Clean-FID with batches of 16. The archived FID was 163.7589 on C500 and 163.7353 on A100. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model cfm_cifar10_32
```
