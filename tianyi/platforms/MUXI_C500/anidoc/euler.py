"""Match the FP16 coefficient rounding of the AniDoc Euler scheduler."""

from diffusers import EulerDiscreteScheduler


def coefficient(value, sample):
    # CUDA rounds each zero-dimensional operand to the latent dtype before the op.
    rounded = value.cpu().to(sample.dtype)
    return rounded.to(sample.device).expand_as(sample).contiguous()


class AniDocEuler(EulerDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        super().set_timesteps(num_inference_steps, device="cpu")
        self.timesteps = self.timesteps.to(device)
        self.sigmas = self.sigmas.to(device)

    def scale_model_input(self, sample, timestep):
        if self.step_index is None:
            self._init_step_index(timestep)
        self.is_scale_input_called = True
        sigma = self.sigmas[self.step_index]
        return sample / coefficient((sigma**2 + 1) ** 0.5, sample)

    def step(self, model_output, timestep, sample):
        index = self.step_index
        sigma = self.sigmas[index]
        # Keep the scheduler's random draw and step index advancement.
        result = super().step(model_output, timestep, sample)
        norm = sigma**2 + 1
        velocity = coefficient(-sigma / norm**0.5, model_output)
        prediction = model_output * velocity + sample / coefficient(norm, sample)
        derivative = (sample - prediction) / coefficient(sigma, sample)
        delta = coefficient(self.sigmas[index + 1] - sigma, sample)
        return type(result)(
            prev_sample=sample + derivative * delta,
            pred_original_sample=prediction,
        )
