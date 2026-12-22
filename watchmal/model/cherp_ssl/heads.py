"""
The hit head of the CheRP SSL track models (track_ssl.py): per query row, from the tracks' light there and the row's state,
the hit logit and the density of the hit's normalised time and charge. The density has learned parameters, so it is
evaluated here, inside the model's forward (DDP), at the targets the engine passes in (dequantised by the loss,
watchmal/loss/hit_recon.py HitReconLoss.dequantise).

Columns (COLUMNS), per query:
  0 logit            hit / no hit
  1 time_nll         -log p(t | event)
  2 charge_nll       -log p(q | event); on censored hits -log(P(q <= edge) / edge): the probability of the zero-charge
                     cell, with everything the density puts below 0 charge, averaged over the cell
  3 time_median      4 charge_median
  5 time_q16         6 time_q84         7 charge_q16       8 charge_q84    (normalised; no gradient)
  9 dark_fraction    the dark floor's share of the expected light
Every NLL is the exact one plus 0.5 log(2 pi) (HALF_LOG_2PI), so the numbers compare with the runs before 2026-12-11. The
time median and quantiles are those of the brightest track's direct peak only.

TrackLightHead: fiTQun's per-PMT likelihood (~/HKSim/WCSim_alma9/fiTQun/fiTQun.cc: nglogL, ftdir, ftsct, fpunhit) with its
closed-form shapes, their parameters learned as functions of the expected light, shared by every PMT and event. The expected
direct and indirect light of each track and its arrival time come from the tracks; the row's state only corrects them within
fixed limits (light by e^(+-log_light_correction), time by +-time_correction_ns): an unbounded correction let the rows predict
the hits without the tracks (slot_track, 2026-12-18). mu = the tracks' light + a fixed dark floor.
- occupancy: P(unhit) = exp(-eff(log mu) mu), eff in (0, 1) a learned shared function (the threshold correction);
- charge: a mixture of num_charge_components Gaussians in normalised log charge, from a shared network of log mu; the
  zero-charge cell is scored as the mixture's probability below its edge;
- time: a mixture over every track's direct peak (a Gaussian, offset and width from a shared network of the summed direct
  light) and indirect tail (ftsct's shape, from the summed indirect light) at its own arrival time, and the dark floor
  (uniform over time_window), each weighted by its share of the expected light.
"""
import math

import torch
import torch.nn as nn

from watchmal.model.cherp_ssl.layers import _log1mexp, _zero_linear

COLUMNS = ("logit", "time_nll", "charge_nll", "time_median", "charge_median",
           "time_q16", "time_q84", "charge_q16", "charge_q84", "dark_fraction")
NUM_COLUMNS = len(COLUMNS)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
Z84 = 0.9944578832097535          # the standard normal's 84.13% point (+1 sigma)
LOG_MU_SCALE = 4.0                # log mu is divided by this before the shared shape networks


def _mlp(in_dim, hidden_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU())


def _log_ndtr(z):
    return torch.special.log_ndtr(z)


class _ShapeNet(nn.Module):
    """A shared shape from one number: log mu -> num_out shape parameters. The output layer starts at 0 but for bias_init
    (num_out values or None)."""
    def __init__(self, hidden_dim, num_out, bias_init=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.out = _zero_linear(hidden_dim, num_out)
        if bias_init is not None:
            with torch.no_grad():
                self.out.bias.copy_(torch.as_tensor(bias_init, dtype=self.out.bias.dtype))

    def forward(self, log_mu):
        return self.out(self.net((log_mu / LOG_MU_SCALE)[:, None].to(self.out.weight.dtype))).float()


def _log_gauss(x, mean, log_sigma):
    """log N(x; mean, sigma), exact."""
    z = (x - mean) * torch.exp(-log_sigma)
    return -0.5 * z ** 2 - log_sigma - HALF_LOG_2PI


def _log_scattered(r, offset, log_sigma, log_gamma):
    """fiTQun's scattered-light time shape (fiTQun.cc ftsct), normalised: with u = r - offset, exp(-u^2 / 2 sigma^2) for
    u < 0 and (u / gamma + 1) exp(-u / gamma) for u >= 0, over sigma sqrt(2 pi) / 2 + 2 gamma. Each branch sees only its
    own side of u (the dropped branch never makes a NaN)."""
    sigma, gamma = torch.exp(log_sigma), torch.exp(log_gamma)
    u = r - offset
    u_neg, u_pos = u.clamp_max(0.0), u.clamp_min(0.0) / gamma
    log_norm = -torch.log(sigma * (math.sqrt(2.0 * math.pi) / 2.0) + 2.0 * gamma)
    return log_norm + torch.where(u < 0, -0.5 * (u_neg / sigma) ** 2, torch.log1p(u_pos) - u_pos)


class TrackLightHead(nn.Module):
    """The module docstring's head. time_norm: [min, max] of the Normalize (ns); dark_mu: PE per PMT per window, fixed."""
    def __init__(self, in_dim, hidden_dim=128, time_norm=(550.0, 1900.0), dark_mu=0.0698, log_light_correction=0.5,
                 time_correction_ns=5.0, shape_hidden_dim=64, num_charge_components=3, log_scale_range=(-10.0, 3.0),
                 log_mu_range=(-20.0, 8.0), time_window=(0.0, 1.0), efficiency_init=0.98, charge_bisection_steps=24):
        super().__init__()
        self.num_charge_components = K = int(num_charge_components)
        self.log_scale_range = tuple(log_scale_range)
        self.log_mu_range = tuple(log_mu_range)
        self.time_window = tuple(float(v) for v in time_window)
        self.charge_bisection_steps = int(charge_bisection_steps)
        self.time_lo, self.time_span = float(time_norm[0]), float(time_norm[1]) - float(time_norm[0])
        self.log_light_correction = float(log_light_correction)
        self.time_correction = float(time_correction_ns) / self.time_span

        self.trunk = _mlp(in_dim, hidden_dim)
        self.out = _zero_linear(hidden_dim, 3)          # the corrections: direct light, indirect light, time; start at 0
        self.register_buffer('log_mu_dark', torch.tensor(math.log(dark_mu)))
        self.efficiency = nn.Sequential(nn.Linear(1, shape_hidden_dim), nn.GELU(), _zero_linear(shape_hidden_dim, 1))
        self.direct_shape = _ShapeNet(shape_hidden_dim, 2)       # offset, log sigma
        self.scattered_shape = _ShapeNet(shape_hidden_dim, 3)    # offset, log sigma, log gamma
        means = torch.linspace(-0.5, 0.5, K) if K > 1 else torch.zeros(1)
        self.charge_shape = _ShapeNet(shape_hidden_dim, 3 * K,  # K weight logits, K means, K log sigmas
                                      bias_init=torch.cat([torch.zeros(K), means, torch.zeros(K)]))
        with torch.no_grad():                                    # starts near the data's scales
            self.efficiency[-1].bias.fill_(math.log(efficiency_init / (1.0 - efficiency_init)))
            self.direct_shape.out.bias[1] = math.log(50.0 / self.time_span)
            self.scattered_shape.out.bias[1:] = torch.tensor([50.0, 100.0]).div(self.time_span).log()
            self.charge_shape.out.bias[K:2 * K] = torch.linspace(0.05, 0.4, K)      # log1p(PE) / log1p(1000)
            self.charge_shape.out.bias[2 * K:] = -2.0

    def _charge_mixture(self, log_mu):
        K = self.num_charge_components
        p = self.charge_shape(log_mu)
        log_w = torch.log_softmax(p[:, :K], dim=-1)
        mean = p[:, K:2 * K]
        log_sigma = p[:, 2 * K:].clamp(*self.log_scale_range)
        return log_w, mean, log_sigma

    @staticmethod
    def _mixture_log_cdf(x, log_w, mean, log_sigma):
        """x (Q,) or (Q, M) -> log P(q <= x) of each query's mixture, the same shape as x."""
        xs = x[..., None]
        z = (xs - mean[:, None, :] if x.dim() == 2 else xs - mean) * torch.exp(-(log_sigma[:, None, :] if x.dim() == 2 else log_sigma))
        lw = log_w[:, None, :] if x.dim() == 2 else log_w
        return torch.logsumexp(lw + _log_ndtr(z), dim=-1)

    @torch.no_grad()
    def _charge_quantiles(self, log_w, mean, log_sigma, probs):
        """The mixture's quantiles at probs, by bisection on its CDF (no gradient). -> (Q, len(probs))."""
        spread = 8.0 * torch.exp(log_sigma)
        lo = (mean - spread).amin(dim=-1, keepdim=True).expand(-1, len(probs)).clone()
        hi = (mean + spread).amax(dim=-1, keepdim=True).expand(-1, len(probs)).clone()
        log_p = torch.log(torch.tensor(probs, device=mean.device, dtype=mean.dtype))[None, :]
        for _ in range(self.charge_bisection_steps):
            mid = 0.5 * (lo + hi)
            below = self._mixture_log_cdf(mid, log_w, mean, log_sigma) < log_p
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def forward(self, state, light, target, censored):
        """state (Q, C); light: the tracks' log_direct, log_indirect, arrival (Q, S) at the query rows, and optionally
        time_blur (S,) ns; target (Q, 2), censored (Q,). Returns (Q, NUM_COLUMNS)."""
        c = torch.tanh(self.out(self.trunk(state)).float())                                 # (Q, 3), starts at 0
        target = target.float()
        t, q = target[:, 0], target[:, 1]
        log_d = (light['log_direct'] + self.log_light_correction * c[:, 0:1]).clamp(*self.log_mu_range)      # (Q, S)
        log_s = (light['log_indirect'] + self.log_light_correction * c[:, 1:2]).clamp(*self.log_mu_range)
        tau = (light['arrival'] - self.time_lo) / self.time_span + self.time_correction * c[:, 2:3]
        log_k = self.log_mu_dark.float().expand_as(t)[:, None]
        log_mu = torch.logsumexp(torch.cat([log_d, log_s, log_k], dim=1), dim=1)
        mu = torch.exp(log_mu)

        ##occupancy and charge from the summed light
        eff = torch.sigmoid(self.efficiency((log_mu / LOG_MU_SCALE)[:, None].to(self.efficiency[0].weight.dtype)).float()[:, 0])
        mu_eff = eff * mu
        logit = _log1mexp(mu_eff) + mu_eff
        log_w, c_mean, c_log_sigma = self._charge_mixture(log_mu)
        charge_lp = torch.logsumexp(log_w + _log_gauss(q[:, None], c_mean, c_log_sigma), dim=-1)
        censored_lp = self._mixture_log_cdf(q, log_w, c_mean, c_log_sigma) - torch.log(q.clamp_min(1e-12))
        charge_lp = torch.where(censored, censored_lp, charge_lp)

        ##time: every track's direct peak and late tail at its own arrival time, and the dark floor
        r = t[:, None] - tau
        d = self.direct_shape(torch.logsumexp(log_d, dim=1))
        d_off, d_log_sigma = d[:, 0:1], d[:, 1:2].clamp(*self.log_scale_range).expand_as(log_d)
        if 'time_blur' in light:                                                            # (S,) ns, added in quadrature
            d_log_sigma = 0.5 * torch.log(torch.exp(2.0 * d_log_sigma) + (light['time_blur'] / self.time_span) ** 2)
        sc = self.scattered_shape(torch.logsumexp(log_s, dim=1))
        s_off, s_log_sigma, s_log_gamma = sc[:, 0:1], sc[:, 1:2].clamp(*self.log_scale_range), sc[:, 2:3].clamp(*self.log_scale_range)
        lo, hi = self.time_window
        in_window = (t >= lo) & (t <= hi)
        log_uniform = torch.where(in_window, torch.full_like(t, -math.log(hi - lo)), torch.full_like(t, -float("inf")))
        time_lp = torch.logsumexp(torch.cat([log_d + _log_gauss(r, d_off, d_log_sigma),
                                             log_s + _log_scattered(r, s_off, s_log_sigma, s_log_gamma),
                                             log_k + log_uniform[:, None]], dim=1), dim=1) - log_mu

        with torch.no_grad():
            best = log_d.argmax(dim=1, keepdim=True)                                        # the brightest track's peak
            t_med = (tau + d_off).gather(1, best).squeeze(1)
            half = Z84 * torch.exp(d_log_sigma.gather(1, best).squeeze(1))
            cq = self._charge_quantiles(log_w, c_mean, c_log_sigma, (0.5, 0.15865525393145707, 0.8413447460685429))
            summary = torch.stack([t_med, cq[:, 0], t_med - half, t_med + half, cq[:, 1], cq[:, 2],
                                   torch.exp(log_k[:, 0] - log_mu)], dim=1)
        return torch.cat([logit[:, None], (-time_lp - HALF_LOG_2PI)[:, None], (-charge_lp - HALF_LOG_2PI)[:, None],
                          summary], dim=1)
