import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.unet import UNet


def cosine_beta_schedule(timesteps, s=0.008):
    # Nichol & Dhariwal 2021: alpha_bar(t) = cos^2(((t/T + s) / (1 + s)) * pi/2)
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alpha_bars = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bars = alpha_bars / alpha_bars[0]
    betas = 1 - alpha_bars[1:] / alpha_bars[:-1]
    return betas.clamp(max=0.999).float()


class Diffusion(nn.Module):

    def __init__(self, image_size, timesteps, device, dtype, start_t=950):
        super().__init__()
        self.image_size = image_size
        self.timesteps = timesteps
        self.start_t = start_t   # sampling starts here, not at T - 1 (see start_noise)
        self.device = device
        self.dtype = dtype

        self.unet = UNet(device=device, dtype=dtype)

        # noise schedule, kept in fp32 as buffers so they move with the model and are saved with it
        betas = cosine_beta_schedule(timesteps)
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.ones(1), alpha_bars[:-1]])

        self.register_buffer("betas", betas.to(device))
        self.register_buffer("alphas", alphas.to(device))
        self.register_buffer("alpha_bars", alpha_bars.to(device))
        self.register_buffer("alpha_bars_prev", alpha_bars_prev.to(device))
        # variance of q(x_{t-1} | x_t, x_0)
        self.register_buffer("posterior_var",
                             (betas * (1 - alpha_bars_prev) / (1 - alpha_bars)).to(device))
        # per-channel mean of the training images in [-1, 1], set with set_data_mean before sampling.
        # Not saved in checkpoints (persistent=False), so older checkpoints still load.
        self.register_buffer("data_mean", torch.zeros(1, 3, 1, 1, device=device), persistent=False)

    def add_noise(self, x0, t, noise):
        # forward process q(x_t | x_0): x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * eps
        a = self.alpha_bars[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def compute_loss(self, x0):
        # x0: (B, 3, H, W) clean images in [-1, 1]
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred_noise = self.unet(self.add_noise(x0, t, noise), t)
        return F.mse_loss(pred_noise.float(), noise.float())

    def set_data_mean(self, images):
        # images: (N, 3, H, W) training images in [-1, 1]
        self.data_mean.copy_(images.mean(dim=(0, 2, 3)).view(1, 3, 1, 1))

    def start_noise(self, noise):
        # The cosine schedule ends at alpha_bar ~ 1e-9. For t > ~950 the eps-model cannot recover the
        # colour of x0: x0 = (x_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar) divides a tiny eps
        # error by a tiny sqrt(alpha_bar), and sampling from there gives saturated green/teal/orange
        # images. At that noise level the best guess of x0 is the data mean, so start at start_t
        # from x_start ~ q(x_start | x0 = data_mean).
        a = self.alpha_bars[self.start_t]
        return a.sqrt() * self.data_mean + (1 - a).sqrt() * noise

    def predict_x0(self, x, t, pred_noise):
        # invert the forward process, clamped to the valid image range
        a = self.alpha_bars[t].view(-1, 1, 1, 1)
        return ((x - (1 - a).sqrt() * pred_noise) / a.sqrt()).clamp(-1, 1)

    @torch.no_grad()
    def sample_ddpm(self, noise):
        # ancestral sampling (Ho et al. 2020), one step at a time from start_t down to 0
        x = self.start_noise(noise)
        for i in reversed(range(self.start_t + 1)):
            t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
            x0 = self.predict_x0(x, t, self.unet(x, t))
            # mean of q(x_{t-1} | x_t, x0)
            coef_x0 = self.betas[i] * self.alpha_bars_prev[i].sqrt() / (1 - self.alpha_bars[i])
            coef_xt = (1 - self.alpha_bars_prev[i]) * self.alphas[i].sqrt() / (1 - self.alpha_bars[i])
            x = coef_x0 * x0 + coef_xt * x
            if i > 0:
                x = x + self.posterior_var[i].sqrt() * torch.randn_like(x)
        return x

    @torch.no_grad()
    def sample_ddim(self, noise, steps):
        # deterministic DDIM (Song et al. 2021, eta = 0): same trained model, far fewer steps
        x = self.start_noise(noise)
        ts = torch.linspace(self.start_t, 0, steps, device=x.device).long()
        for idx, i in enumerate(ts):
            t = i.expand(x.shape[0])
            pred_noise = self.unet(x, t)
            x0 = self.predict_x0(x, t, pred_noise)
            a_prev = self.alpha_bars[ts[idx + 1]] if idx + 1 < steps else torch.ones((), device=x.device)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * pred_noise
        return x

    def generate(self, num_samples, ddim_steps=None, noise=None):
        # ddim_steps=None -> full DDPM sampling (start_t + 1 steps); returns images in [-1, 1]
        if noise is None:
            noise = torch.randn(num_samples, 3, self.image_size, self.image_size,
                                device=self.device, dtype=torch.float32)
        if ddim_steps is None:
            return self.sample_ddpm(noise)
        return self.sample_ddim(noise, ddim_steps)

    def sample(self, num_samples, ddim_steps=None, noise=None):
        # returns images in [0, 1] so they can be plotted directly
        was_training = self.training
        self.eval()
        images = self.generate(num_samples, ddim_steps, noise)
        self.train(was_training)
        return ((images + 1) / 2).clamp(0, 1)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    diffusion = Diffusion(image_size=128, timesteps=1000, device=dev, dtype=torch.float32)
    x0 = torch.rand(4, 3, 128, 128, device=dev) * 2 - 1
    print("Loss:", diffusion.compute_loss(x0).item())
    out = diffusion.sample(4, ddim_steps=10)
    print(out.shape, float(out.min()), float(out.max()))
    print("Params (M):", sum(p.numel() for p in diffusion.parameters()) / 1e6)
