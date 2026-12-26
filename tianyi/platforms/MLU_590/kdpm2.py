"""Build KDPM2 ancestral coefficients on CPU before transferring them to MLU."""

from diffusers import KDPM2AncestralDiscreteScheduler


class Scheduler(KDPM2AncestralDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None, num_train_timesteps=None):
        # A device-side calculation can shift intermediate timesteps by one FP32 unit.
        super().set_timesteps(
            num_inference_steps,
            device="cpu",
            num_train_timesteps=num_train_timesteps,
        )
        if device is not None:
            for name in (
                "timesteps",
                "log_sigmas",
                "sigmas_up",
                "sigmas_down",
                "sigmas_interpol",
            ):
                setattr(self, name, getattr(self, name).to(device))
