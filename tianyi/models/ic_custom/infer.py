"""Customize an image from a reference and a text instruction with IC-Custom."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from ic_custom.pipelines.ic_custom_pipeline import ICCustomPipeline
from inference.inference import get_mask_type_ids, prepare_input_images

from tianyi.models.ic_custom.autoencoder import reduce_workspace
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda"):
    fill = config["fill"]
    checkpoint = config["checkpoint"]
    clip = download_files(**config["clip"])
    with TemporaryDirectory(prefix="ic-custom-clip-") as directory:
        # The author's CLIP loader expects tokenizer and encoder files together.
        for name in config["clip"]["files"]:
            (Path(directory) / Path(name).name).symlink_to((clip / name).resolve())
        pipe = ICCustomPipeline(
            clip_path=directory,
            t5_path=snapshot_download(**config["t5"]),
            siglip_path=snapshot_download(**config["siglip"]),
            ae_path=hf_hub_download(**fill, filename="ae.safetensors"),
            dit_path=hf_hub_download(**fill, filename="flux1-fill-dev.safetensors"),
            redux_path=hf_hub_download(**config["redux"]),
            lora_path=hf_hub_download(
                **checkpoint, filename="dit_lora_0x1561.safetensors"
            ),
            img_txt_in_path=hf_hub_download(
                **checkpoint, filename="dit_txt_img_in_0x1561.safetensors"
            ),
            boundary_embeddings_path=hf_hub_download(
                **checkpoint, filename="dit_boundary_embeddings_0x1561.safetensors"
            ),
            task_register_embeddings_path=hf_hub_download(
                **checkpoint, filename="dit_task_register_embeddings_0x1561.safetensors"
            ),
            device=torch.device(device),
            weight_dtype=torch.bfloat16,
            offload=True,
            show_progress=True,
            use_flash_attention=True,
            **config["network"],
        )
    pipe.set_pipeline_offload(True)
    cuda = torch.device(device).type == "cuda"
    reduce_workspace(pipe.ae, inplace_swish=cuda)
    if cuda:
        # The author uses randn_like in both VAE encodes, outside the prompt generator.
        torch.cuda.manual_seed(config["vae_seed"])
    return pipe


@torch.no_grad()
def edit(pipe, request, sampling):
    reference, target, mask = prepare_input_images(str(request["image"]))
    image = pipe(
        prompt=request["prompt"],
        seed=request["seed"],
        width=reference.width + target.width,
        height=target.height,
        img_ref=reference,
        img_target=target,
        mask_target=mask,
        img_ip=reference.copy(),
        cond_w_regions=[reference.width],
        mask_type_ids=get_mask_type_ids("pos-free"),
        **sampling,
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
