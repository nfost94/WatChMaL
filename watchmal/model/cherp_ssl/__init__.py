"""
CheRP SSL with tracks: self-supervised hit reconstruction in which a few track tokens carry the event and every hit
prediction is made from them. No truth is used.

Models (track_ssl.py):
  CheRPTrackSSL            the query rows read the track tokens through the tracks' frame in every Cherenkov layer.
                           Masked views only.
  CheRPTrackBottleneckSSL  the query rows read only tokens built from the final tracks' numbers. Masked views, or the
                           whole event (the track autoencoder).

Data flow:
  watchmal/dataset/graph/ssl_views.py, in the data workers
    AddUnhitPMTs -> RandomCylindricalTransform -> Normalize -> PatchReconViews (masked; pmt_neighbours.py)
                                                            or FullReconViews  (the whole event)
  track_ssl._TrackSSL, the encoder both models share
    tokens            [registers | track tokens]
    plain layers      layers.AttentionLayer (tokens read the visible hits) -> layers.TokenTransformerBlock
                      -> layers.DenseTokenAttentionLayer (visible hits read the tokens)
    theta             init_head(track tokens): 9 numbers per track (track_light.py)
    Cherenkov layers  track_light.TrackDials (each track's light, arrival time and frame at every row)
                      -> track_layers.TrackReadLayer (tracks read the visible hits) -> TokenTransformerBlock
                      -> theta += step_head(track tokens) -> track_layers.TrackWriteLayer (visible hits read the tracks)
    query decoding    each model's own (above)
    overlap penalty   self.penalty; the engine adds its gradient
  heads.TrackLightHead       the per-PMT likelihood at the query rows
  watchmal/loss/hit_recon.py (HitReconLoss), watchmal/engine/graph/ssl.py (SSLEngine)

Modules:
  layers.py        norms, token blocks, the blocked layout, plain n2t / t2n attention, Fourier features
  track_light.py   the track parameters and the light each track makes at each PMT
  track_layers.py  Cherenkov attention, both ways
  heads.py         TrackLightHead
  track_ssl.py     the two models

The parts that follow fiTQun, in the order of its likelihood (the tags are used in the modules):
  [F1] Per-PMT likelihood: P(unhit | mu) on unhit PMTs, (1 - P(unhit | mu)) f_q(q | mu) f_t(t) on hit PMTs
       [Jiang, Sec. 5.1, Eqs. (4), (5)]. heads.TrackLightHead, loss/hit_recon.py.
  [F2] Predicted charge mu: each track's direct light (its emission profile integrated along the track, corrected for
       the distance, the transmission in water and the PMT angular acceptance) and indirect light (the emission profile
       times a scattering function), summed over the tracks [Jiang, Sec. 5.1]. track_light.TrackDials; the scattering
       function is a learned curve here.
  [F3] Cherenkov emission profile: track_light.RING_CURVES, cubics fitted to fiTQun's electron and muon profile tables.
  [F4] Expected hit time t0 + s / c + path n / c [Jiang, Eq. (6)]: track_light.TrackDials. fiTQun takes the light from
       the track's midpoint; here it comes from the point whose cone reaches the PMT. n = 1.38, fiTQun's nwtr.
  [F5] Time likelihood: direct and scattered light taken separately and merged by their predicted intensities, track by
       track [Jiang, Sec. 5.1]. heads.TrackLightHead; the scattered shape is fiTQun's ftsct.
  [F6] Charge likelihood f_q(q | mu) [Jiang, Sec. 5.1]: here a learned Gaussian mixture in log charge, a function of mu.
  [F7] Unhit probability P(unhit | mu) [Jiang, Eq. (5)]: here exp(-EFFICIENCY mu), EFFICIENCY fixed.
  Not from fiTQun: the dark-noise floor in mu and in the time likelihood, CheRPTrackSSL's per-row nudges (zero mean over
  each view), and everything that uses tokens.
  No absolute offsets: the light yield (track_light.LOG_YIELD) and the efficiency are fixed and the direct-time offset is
  0 at 1 PE, so nothing learned can rescale every track's light or shift every t0 (conventions, not calibrations).

References:
  [Jiang]     M. Jiang et al. (Super-Kamiokande), "Atmospheric neutrino oscillation analysis with improved event
              reconstruction in Super-Kamiokande IV", PTEP 2019, 053F01, arXiv:1901.03230. Sec. 5 describes fiTQun.
  [Patterson] R. B. Patterson et al., "The extended-track event reconstruction for MiniBooNE", NIM A 608 (2009) 206,
              arXiv:0902.2222: the method fiTQun is based on [Jiang, Sec. 5].
  fiTQun source (Super-K / Hyper-K fiTQun package): fiTQun.cc (nglogL the likelihood, fpunhit the unhit probability,
  ftdir / ftsct the direct / scattered time shapes); Cherenkov profile tables CProf_11 (electrons), CProf_13 (muons).
"""
