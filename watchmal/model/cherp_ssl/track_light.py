"""
The tracks of the track models (track_ssl.py) and the light each makes at each PMT (TrackDials): the predicted charge [F2]
and expected time [F4] of an extended track, as in fiTQun (tags and references: cherp_ssl/__init__.py).

Track (NUM_TRACK = 9 raw numbers): direction d, vertex v (cm), start time t0 (ns), and two dials:
- light: ln N, N the Cherenkov photons the track makes (down to "off");
- type: in [0, 1], 0 muon-like, 1 electron-like (gammas too). Smooth and bounded, starting at 1/2. Not a probability.
The dials set the whole ring [F3]. Each ring setting (RING_CURVES) is a cubic in ln N for muons and one for electrons, and
the type slides between the two (in the log for the widths and the length, in the logit for the shoulder share): the cone
angle tc (a slow muon's is smaller), the widths of the sharp edge and of the shoulders, the shoulders' share, the track
length l, and the momentum (momentum(), for probes). The cubics were fitted once to fiTQun's Cherenkov profile tables
(CProf_11 electrons, 25-3000 MeV/c; CProf_13 muons, 160-3000 MeV/c) and put 3-7% (e) and 5-11% (mu) of the light at the
wrong angle. Not learned.

Light at a PMT at x, with theta0 and theta0 + D its angles off the track seen from the track's start and end, and K the
cumulative of the edge shape (two logistics around tc, sharp and shoulder):
    direct   = yield N [K(theta0 + D) - K(theta0)] / l x (r / rho^2) exp(-path / L_att) f(incidence)
    indirect = yield N x (at most INDIRECT_MAX) x a learned curve of the angle and distance from the vertex
    arrival  = t0 + s / c + path n / c,   s the emission point, held within the track
That is light made evenly along the track, each part of it at tc up to the edge shape, corrected for distance,
transmission and angular acceptance as in [F2]; the indirect curve stands in for fiTQun's scattering function. yield
(PE cm^2 per photon) is one fixed number, LOG_YIELD: it sets the unit of the light, so it is held, not learned (a learned
yield trades with every track's ln N and the light scale drifts); f = 0.1 + 0.9 cos(incidence). The model's blur (radians) is
added in quadrature to both widths. Approximations: the light even along the track (a shower's is not), beta = 1 in the
arrival time, one attenuation length.

Start times: the first tracks are prompt, t0 free around START_NS. The last num_delayed are delayed (decay electrons):
t0 = the prompt tracks' light-weighted mean t0 (no gradient) + a delay from DELAY_MIN_NS to the end of the window, a
sigmoid that starts half way.

The rows come in blocks of one event each (layers.block_layout): settings() turns the raw tracks into everything a ring
needs, once, and forward() takes each block's tracks once, not each row's.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from watchmal.model.cherp_ssl.layers import _log1mexp, _zero_linear

C_CM_PER_NS = 29.9792458
N_WATER = 1.38                    # index for the light's travel time, fiTQun's nwtr [F4]
ATTENUATION_CM = 8000.0           # placeholder, not tuned
VERTEX_SCALE_CM = 1000.0
VERTEX_LIMIT_CM = 3500.0          # per axis; the PMTs sit within +-3300 cm
LENGTH_SCALE_CM = 500.0           # lengths enter as asinh(x / scale)
CAP_Z_CM = 3275.0                 # PMTs beyond are on the end caps (barrel up to 3250, caps 3296)
NUM_TRACK = 9                     # raw numbers per track

# x = (ln N - 11) / 2, N held within RING_LN_N: the settings' cubics in x, (muon, electron) x coefficients of 1, x, x^2, x^3
RING_CURVES = {
    'cone_deg':      ((38.741, 5.4359, -2.4585, -0.4281), (41.999, -0.4813, 0.2618, -0.1866)),
    'ln_sharp_deg':  ((0.6147, -0.2713, -0.0650, 0.0210), (1.2446, -0.3599, 0.1487, 0.0032)),
    'ln_wide_deg':   ((2.7720, 0.0799, 0.1201, 0.0229), (2.9838, -0.1255, 0.0646, 0.0154)),
    'logit_wide':    ((-1.8469, 0.1656, 0.0612, -0.0665), (-0.3994, 0.5189, -0.1988, -0.0556)),
    'ln_length_cm':  ((5.0946, 1.8601, 0.0221, -0.0768), (4.7148, 1.4248, -0.9701, 0.3359)),
    'ln_momentum':   ((6.2669, 1.1581, 0.3248, 0.0253), (5.7577, 2.0086, 0.0008, -0.0040)),
}
RING_LN_N = ((7.35, 13.3), (8.46, 13.3))      # the fitted range of ln N, (muon, electron)
LN_N_MID, LN_N_HALF, LN_N_START = 7.7, 5.7, 3.0   # ln N within 2.0 (off) to 13.4 (~3 GeV); raw 0 gives 10.4
TYPE_LIMIT = 3.0                              # the type's sigmoid is used within +-3, so that its ends keep a gradient
START_NS = 900.0                              # the prompt tracks; the window is 550-1900 ns
DELAY_MIN_NS, WINDOW_END_NS = 100.0, 1900.0   # a delayed track's t0: at least this after the prompt time, up to the end
T0_SCALE_NS = 100.0
LOG_YIELD = -9.58                             # ln PE per photon at 10 m, fixed: the light's unit (a convention, not a calibration)
INDIRECT_MAX = 0.5                            # the indirect light, at most the direct light's average over all directions
INDIRECT_INIT = -3.0                          # its curve's start: sigmoid(-3) = 5% of that maximum
NUM_SETTINGS = 13                             # TrackDials.settings, per track
INDIRECT_HIDDEN = 32                          # width of the indirect light's curve


def pmt_normals(pos):
    """(N, 3) cm -> the PMTs' inward unit normals: barrel towards the axis, caps along z."""
    cap = pos[:, 2:3].abs() > CAP_Z_CM
    barrel = torch.cat([-pos[:, :2] / pos[:, :2].norm(dim=1, keepdim=True).clamp_min(1.0), torch.zeros_like(pos[:, :1])], 1)
    end = torch.cat([torch.zeros_like(pos[:, :2]), -torch.sign(pos[:, 2:3])], 1)
    return torch.where(cap, end, barrel)


class TrackDials(nn.Module):
    """The light of each track at each PMT (module docstring). Learned: the curve of the indirect light."""
    def __init__(self, num_delayed=2):
        super().__init__()
        self.num_delayed = int(num_delayed)
        self.indirect = nn.Sequential(nn.Linear(2, INDIRECT_HIDDEN), nn.GELU(), _zero_linear(INDIRECT_HIDDEN, 1))
        with torch.no_grad():
            self.indirect[-1].bias.fill_(INDIRECT_INIT)
        self.register_buffer('curves', torch.tensor([RING_CURVES[k] for k in RING_CURVES]), persistent=False)    # (6, 2, 4)
        self.register_buffer('ln_n_range', torch.tensor(RING_LN_N), persistent=False)                             # (2, 2)

    @staticmethod
    def dials(theta):
        """theta (..., 9) raw -> ln N, type in [0, 1] (each ...)."""
        ln_n = LN_N_MID + LN_N_HALF * torch.tanh((theta[..., 7].float() + LN_N_START) / LN_N_HALF)
        x = TYPE_LIMIT * torch.tanh(theta[..., 8].float() / TYPE_LIMIT)
        return ln_n, 0.5 + 0.5 * torch.tanh(x / 2.0) / math.tanh(TYPE_LIMIT / 2.0)

    def ring(self, ln_n, kind):
        """The ring's settings, name -> (...): RING_CURVES at ln N, slid between muon and electron by the type."""
        x = (torch.stack([ln_n, ln_n], -1).clamp(self.ln_n_range[:, 0], self.ln_n_range[:, 1]) - 11.0) / 2.0          # (..., 2)
        powers = torch.stack([torch.ones_like(x), x, x ** 2, x ** 3], -1)                                           # (..., 2, 4)
        ends = (powers.unsqueeze(-3) * self.curves).sum(-1)                                                         # (..., 6, 2)
        value = ends[..., 0] + kind.unsqueeze(-1) * (ends[..., 1] - ends[..., 0])
        return dict(zip(RING_CURVES, value.unbind(-1)))

    def start_time(self, raw, ln_n):
        """raw, ln_n (..., S) -> t0 (..., S) ns: the prompt tracks', then the num_delayed delayed ones' (module docstring)."""
        t0 = START_NS + T0_SCALE_NS * raw
        if not self.num_delayed:
            return t0
        prompt, delay = t0[..., :-self.num_delayed], raw[..., -self.num_delayed:]
        first = (torch.softmax(ln_n[..., :-self.num_delayed], -1) * prompt).sum(-1, keepdim=True).detach() + DELAY_MIN_NS
        first = first.clamp_max(WINDOW_END_NS - DELAY_MIN_NS)
        return torch.cat([prompt, first + (WINDOW_END_NS - first) * torch.sigmoid(delay)], dim=-1)

    def physical(self, theta):
        """theta (..., S, 9) raw, all S tracks of an event -> d (..., 3), v (..., 3) cm, t0 ns, ln N, length cm (each ...)."""
        theta = theta.float()
        ln_n, kind = self.dials(theta)
        v = VERTEX_LIMIT_CM * torch.tanh(theta[..., 3:6] * (VERTEX_SCALE_CM / VERTEX_LIMIT_CM))
        return (F.normalize(theta[..., 0:3], dim=-1, eps=1e-6), v, self.start_time(theta[..., 6], ln_n), ln_n,
                torch.exp(self.ring(ln_n, kind)['ln_length_cm']))

    def momentum(self, theta):
        """(...) MeV/c: the momentum the two dials imply."""
        return torch.exp(self.ring(*self.dials(theta))['ln_momentum'])

    def settings(self, theta, blur):
        """theta (B, S, 9) raw, blur in radians -> (B, S, NUM_SETTINGS), all a ring needs: d, v, t0, ln N, length, cone, sharp
        and wide width, logit of the wide share."""
        d, v, t0, ln_n, length = self.physical(theta)
        ring = self.ring(*self.dials(theta))
        sharp, wide = (torch.sqrt(torch.deg2rad(torch.exp(ring[k])) ** 2 + blur ** 2) for k in ('ln_sharp_deg', 'ln_wide_deg'))
        return torch.cat([d, v, torch.stack([t0, ln_n, length, torch.deg2rad(ring['cone_deg']), sharp, wide,
                                             ring['logit_wide']], dim=-1)], dim=-1)

    def forward(self, pos, block_event, settings):
        """pos (blocks, rows, 3) cm, block_event (blocks,), settings (B, S, NUM_SETTINGS). Returns a dict of (blocks, rows, S)
        tensors: log_ring (<= 0, the sharp edge only, 0 at the middle of the ring), log_direct and log_indirect (log PE),
        arrival (ns); and geometry (blocks, rows, S, 9) for the attention."""
        p = settings[block_event].unsqueeze(1)                                                          # (blocks, 1, S, 13)
        d, v = p[..., 0:3], p[..., 3:6]
        t0, ln_n, length, tc, sharp, wide, logit_wide = p[..., 6:].unbind(-1)

        rel = pos.unsqueeze(2) - v
        a = (rel * d).sum(-1)
        perp = rel - a.unsqueeze(-1) * d
        rho = torch.sqrt((perp ** 2).sum(-1) + 1.0)
        r = torch.sqrt((rel ** 2).sum(-1) + 1.0)

        ##the emission point: where the cone reaches x from, held within the track
        s = a - rho / torch.tan(tc)
        s_on = torch.minimum(s.clamp_min(0.0), length)
        ray = rel - s_on.unsqueeze(-1) * d
        path = torch.sqrt((ray ** 2).sum(-1) + 1.0)
        normal = pmt_normals(pos.flatten(0, 1)).view(pos.shape).unsqueeze(2)
        facing = 0.1 + 0.9 * (-(ray * normal).sum(-1) / path).clamp_min(0.0)

        ##the light between the angles from the track's two ends
        theta0 = torch.atan2(rho, a)
        opening = torch.atan2(length * rho, r ** 2 - a * length)

        def edge(width):
            """log [K(theta0 + opening) - K(theta0)] of a logistic edge, and the same over its largest value for this opening."""
            lo, gap = (theta0 - tc) / width, (opening / width).clamp_min(1e-6)
            base = lo + gap - F.softplus(lo + gap) - F.softplus(lo)
            return base + _log1mexp(gap), base + 2.0 * torch.log1p(torch.exp(-gap / 2.0))

        log_sharp, log_ring = edge(sharp)
        log_wide, _ = edge(wide)
        log_edge = torch.logaddexp(F.logsigmoid(-logit_wide) + log_sharp, F.logsigmoid(logit_wide) + log_wide)
        log_n = LOG_YIELD + ln_n                                                             # PE at 10 m per unit of profile
        near = torch.log(path / (rho ** 2 + (0.05 * path) ** 2) * (1000.0 ** 2) / length)
        log_direct = log_n + log_edge + near - path / ATTENUATION_CM + torch.log(facing)

        cos_a, L = a / r, LENGTH_SCALE_CM
        far = torch.asinh(r / L)
        curve = self.indirect(torch.stack([cos_a, far], dim=-1)).float().squeeze(-1)
        log_indirect = log_n + math.log(INDIRECT_MAX) + F.logsigmoid(curve)

        geometry = torch.cat([torch.stack([far, torch.asinh(a / L), torch.asinh(rho / L), torch.asinh(s / L), cos_a,
                                           cos_a - torch.cos(tc)], dim=-1), perp / rho.unsqueeze(-1)], dim=-1)
        return dict(log_ring=log_ring, log_direct=log_direct, log_indirect=log_indirect,
                    arrival=t0 + s_on / C_CM_PER_NS + path * N_WATER / C_CM_PER_NS, geometry=geometry)
