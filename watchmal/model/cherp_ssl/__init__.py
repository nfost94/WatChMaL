"""
CheRP SSL with tracks (feature branch feat/cherp-ssl-tracks, 2026-12-22):
  layers.py        the shared layers (norms, token blocks, blocked layout, plain n2t / t2n, Fourier features)
  track_light.py   the tracks (direction, vertex, t0, light and type dials) and the light each makes at each PMT
  track_layers.py  Cherenkov attention: TrackReadLayer (tracks read hits), TrackWriteLayer (rows read tracks)
  heads.py         TrackLightHead, the hit head
  track_ssl.py     the models: CheRPTrackSSL (masked) and CheRPTrackBottleneckSSL (masked, or the whole event)
Engine watchmal/engine/graph/pretrain_hit_recon.py, loss watchmal/loss/hit_recon.py, views
watchmal/dataset/graph/ssl_views.py. The models tried before (blocked / Perceiver MAEs, iBOT, slot_track, track_dials) are
on the local branch cherp-ssl.
"""
