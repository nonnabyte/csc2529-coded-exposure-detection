"""Physics-based sensor: electrons -> digital numbers (PLAN_V2, Stage 2.4).

Noise formation follows ELD (Wei et al., CVPR 2020 / TPAMI 2021, Sec. 3.1) and the
quantization / clipping of Onzon et al. (CVPR 2021, Eqs. 1-3):

    e  = min(Poisson(signal electrons), full well)
    D  = K * e + N_read + N_row          (DN, before quantization)
    N_read ~ Tukey-lambda(lambda; 0, sigma_TL)   long-tailed read noise
    N_row  ~ N(0, sigma_row) per row             banding
    raw = clip(round(D), -black, white - black)   (DN above black level)

K is the overall system gain (DN / e-, set by ISO). sigma_TL and sigma_row depend
on K through the log-linear joint distributions ELD fits per camera (Fig. 9):
    log sigma = slope * log K + bias (+ N(0, sigma) per image).
Parameters are ELD's released calibration for the Sony A7S2 (14-bit,
camera_params/release/SonyA7S2_params.npy, decoded without unpickling). The
Tukey shape lambda is taken from ELD's per-ISO list (Profile-1 G_shape),
interpolated over log K, *assuming* the list is ordered by increasing ISO (not
documented in the release; the effect is the tail weight, between near-Gaussian
lambda = 0.13 and heavy-tailed lambda = -0.14). ELD's colour-biased DC term is left out (small, and the
decoder can learn a constant offset).

Exposure control: auto-ISO. Each capture picks K so that the expected mean of the
frame lands at `target` of the white level, clipped to the sensor's [K_min, K_max]
(dim light runs out of gain, bright light runs out of headroom). Pixels brighter
than white - black clip.
"""
import math

import torch

SONY_A7S2 = {
    "bits": 14, "black": 512,
    "K_min": 0.0939, "K_max": 6.0106,                       # DN / e-
    "G_scale": {"slope": 0.4621, "bias": 0.5657, "sigma": 0.2634},   # Tukey scale (DN)
    "R_scale": {"slope": 0.5275, "bias": -0.5917, "sigma": 0.2943},  # row noise (DN)
    "G_shape": [0.1143, 0.1286, 0.0571, 0.0429, 0.0, 0.0, -0.0429, -0.0571, -0.0857, -0.0857,
                -0.0857, -0.0857, -0.1143, -0.1143, -0.1429, -0.1286, -0.1429, -0.1429],
}


def tukey_lambda(shape, lam, scale, generator=None, device="cpu"):
    """Tukey-lambda samples via the quantile function Q(u) = (u^l - (1-u)^l) / l
    (l -> 0: logistic log(u / (1-u))). lam, scale: [B] (broadcast over shape[1:])."""
    u = torch.rand(shape, generator=generator, device=device).clamp(1e-6, 1 - 1e-6)
    lam = lam.view(-1, *([1] * (len(shape) - 1)))
    scale = scale.view(-1, *([1] * (len(shape) - 1)))
    small = lam.abs() < 1e-4
    lam_safe = torch.where(small, torch.ones_like(lam), lam)
    q = torch.where(small, torch.log(u / (1 - u)), (u ** lam_safe - (1 - u) ** lam_safe) / lam_safe)
    return scale * q


class Sensor:
    def __init__(self, params=SONY_A7S2, target=0.18, read_scale=1.0):
        """target: mean exposure as a fraction of the white level (auto-ISO).
        read_scale: multiplies the read and row noise (the sigma_r ablation)."""
        self.p, self.target, self.read_scale = params, target, read_scale
        self.white = 2 ** params["bits"] - 1 - params["black"]          # usable DN range
        self.full_well = self.white / params["K_min"]                     # e- at base ISO

    def gain(self, mean_e):
        """Auto-ISO: K = target * white / mean electrons, within the sensor's range."""
        return (self.target * self.white / mean_e.clamp_min(1e-6)).clamp(self.p["K_min"], self.p["K_max"])

    def _lambda(self, K):
        shapes = torch.tensor(self.p["G_shape"], device=K.device)
        pos = (K.log() - math.log(self.p["K_min"])) / (math.log(self.p["K_max"]) - math.log(self.p["K_min"]))
        idx = pos.clamp(0, 1) * (len(shapes) - 1)
        lo = idx.floor().long().clamp(max=len(shapes) - 2)
        w = idx - lo
        return shapes[lo] * (1 - w) + shapes[lo + 1] * w

    def _scale(self, K, name, generator=None):
        c = self.p[name]
        jitter = c["sigma"] * torch.randn(K.shape, generator=generator, device=K.device) if generator is not None \
            else c["sigma"] * torch.randn_like(K)
        return torch.exp(c["slope"] * K.log() + c["bias"] + jitter) * self.read_scale

    def capture(self, electrons, K, generator=None, noise="poisson", readouts=1):
        """electrons: expected e- [B, C, H, W] (C = 4 Bayer planes per readout,
        readout-major for a burst); K: [B] DN / e-. Every readout draws its own row
        noise (banding differs from frame to frame, so a burst averages it down).
        noise: "poisson" (exact, evaluation), "gaussian" (shot noise as
        e + sqrt(e) * eps so gradients reach the code; rounding passes
        gradients straight through, clipped pixels pass none), or "none".
        Returns DN [B, C, H, W] with the black level subtracted, in
        [-black, white]: like real raw, read noise can go below black and is kept
        (clipping it at 0 would bias dark images upward)."""
        Kb = K.view(-1, 1, 1, 1)
        if noise == "none":
            return (electrons.clamp(0, self.full_well) * Kb).clamp(max=self.white)
        if noise == "poisson":
            e = torch.poisson(electrons.detach().clamp_min(0), generator=generator)
        elif noise == "gaussian":
            eps = torch.randn(electrons.shape, generator=generator, device=electrons.device)
            e = electrons + electrons.clamp_min(1e-8).sqrt() * eps
        else:
            raise ValueError(f"unknown noise mode {noise!r}")
        e = e.clamp(0.0, self.full_well)        # saturated pixels carry no gradient
        D = e * Kb
        D = D + tukey_lambda(e.shape, self._lambda(K), self._scale(K, "G_scale", generator), generator, e.device)
        B, C, H = e.shape[:3]
        row = torch.randn(B, 1, H, 1, generator=generator, device=e.device) if readouts == 1 else \
            torch.randn(B, readouts, 1, H, 1, generator=generator, device=e.device) \
            .expand(B, readouts, C // readouts, H, 1).reshape(B, C, H, 1)
        D = D + self._scale(K, "R_scale", generator).view(-1, 1, 1, 1) * row
        D = D + (torch.round(D) - D).detach()                       # quantization (straight-through)
        return D.clamp(-float(self.p["black"]), float(self.white))   # raw keeps noise below black

    def read_noise_e(self, K):
        """Approximate read-noise std in electrons at gain K (Tukey-lambda std via sampling)."""
        z = tukey_lambda((K.numel(), 20000), self._lambda(K), torch.ones_like(K), device=K.device)
        return z.std(1) * torch.exp(self.p["G_scale"]["slope"] * K.log() + self.p["G_scale"]["bias"]) \
            * self.read_scale / K
