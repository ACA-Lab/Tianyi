"""Generate a 1024 × 1024 image with SANA-1600M on MLU590."""

import json
from io import BytesIO
from pathlib import Path

import torch
import yaml
from dpm_solver import DPM_Solver, NoiseScheduleFlow, model_wrapper
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torchvision.utils import save_image

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

from . import transformer

CONFIG = Path(__file__).resolve().parents[3] / "models/sana_1600m_1024/config.json"
SOURCE = Path("/opt/tianyi/sana-video-native")
DEVICE = "mlu:0"


def load_models(settings):
    from diffusers import AutoencoderDC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import gemma
    from .convert import transformer as convert

    denoiser = convert(hf_hub_download(**settings["checkpoint"])).to(DEVICE)
    transformer.install(denoiser)
    vae = (
        AutoencoderDC.from_pretrained(
            snapshot_download(**settings["vae"]),
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        .eval()
        .to(DEVICE)
    )
    path = snapshot_download(**settings["text_encoder"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    encoder = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .get_decoder()
        .eval()
        .to(DEVICE)
    )
    gemma.install(encoder)
    return denoiser, vae, tokenizer, encoder


def encode(tokenizer, encoder, text, length):
    tokens = tokenizer(
        text,
        max_length=length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(DEVICE)
    return encoder(tokens.input_ids, tokens.attention_mask)[0][
        :, None
    ], tokens.attention_mask


def sample(denoiser, settings, shift, seed, context, mask, null):
    def predict(x, t, cond):
        # The native SanaMS model converts each flow timestep to an integer.
        return denoiser(
            x.bfloat16(),
            encoder_hidden_states=cond.squeeze(1).bfloat16(),
            encoder_attention_mask=mask.repeat(len(x), 1),
            timestep=t.long().float(),
            return_dict=False,
        )[0]

    schedule = NoiseScheduleFlow(schedule="discrete_flow")
    model = model_wrapper(
        predict,
        schedule,
        model_type="flow",
        guidance_type="classifier-free",
        condition=context,
        unconditional_condition=null,
        guidance_scale=settings["guidance"],
        interval_guidance=[0, 1],
    )
    solver = DPM_Solver(model, schedule, algorithm_type="dpmsolver++")
    noise, _ = normal_noise(seed, 32 * 32 * 32)
    latent = torch.from_numpy(noise).reshape(1, 32, 32, 32).to(DEVICE)
    return solver.sample(
        latent,
        steps=settings["steps"],
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=shift,
    )


def decode(vae, latent, output):
    image = vae.decode(latent.float() / vae.config.scaling_factor, return_dict=False)[0]
    # Preserve the native sampler's JPEG round trip before writing the requested PNG.
    jpeg = BytesIO()
    save_image(image, jpeg, format="JPEG", nrow=1, normalize=True, value_range=(-1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(jpeg) as result:
        result.convert("RGB").save(output)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    settings = json.loads(CONFIG.read_text())
    config = yaml.safe_load((SOURCE / settings["model_config"]).read_text())
    set_precision()
    torch.manual_seed(settings["load_seed"])
    denoiser, vae, tokenizer, encoder = load_models(settings)
    length = config["text_encoder"]["model_max_length"]
    prefix = "\n".join(config["text_encoder"]["chi_prompt"])
    max_length = len(tokenizer.encode(prefix)) + length - 2
    select = [0] + list(range(1 - length, 0))
    null, _ = encode(tokenizer, encoder, "", length)
    for request in requests:
        prompt = prefix + request["prompt"].strip()
        hidden, mask = encode(tokenizer, encoder, [prompt], max_length)
        latent = sample(
            denoiser,
            settings,
            config["scheduler"]["flow_shift"],
            request["seed"],
            hidden[:, :, select],
            mask[:, select],
            null,
        )
        decode(vae, latent, Path(request["output"]))


if __name__ == "__main__":
    main()
