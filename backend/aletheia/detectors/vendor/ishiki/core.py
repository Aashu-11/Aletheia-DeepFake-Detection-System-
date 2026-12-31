"""Ishiki-Deepfake-0.5 as one nn.Module (Arena port of ishiki-labs/ishiki-deepfake-0.5 inference.py, MIT).

The upstream `create_predictor` closure is split into two parts so the heavy part can run as a TensorRT engine:
  trunk(b)      normalised waveform (B, 64600) -> 12 tapped wav2vec2 layer states (B, 12, 201, 1024), float32
  head(b, taps) hand-crafted statistics + linear/quadratic heads + AASIST back-end -> score
Arithmetic follows upstream line by line (single crop: upstream `predict(wavs1)` without wavs2/wavs3).
Upstream score is HIGHER = SPOOF; the Arena wrapper negates it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from . import aasist as ishiki_aasist
from . import modules as im

TAP_12 = [0, 2, 5, 8, 10, 12, 14, 16, 18, 20, 22, 24]
WINDOW = 64600

_HEAD_VECS = ["W_wb_10S", "Wq_wb_10S", "W_wb_wild_10S", "Wq_wb_wild_10S", "W_pstn_10S", "Wq_pstn_10S", "W_asv5_10S",
              "Wq_asv5_10S", "W_inv_10S", "mu_quad_10S", "oinv_quad_10S", "w_spec_wb", "w_spec_asv5", "wq_spec544",
              "mu_h544", "oinv_h544", "W_rout_asv5_7S", "w_rout_asv5_stsp", "W_rout_wild_7S", "w_rout_wild_stsp"]
_HEAD_SCALARS = ["b_wb_10S", "bq_wb_10S", "b_wb_wild_10S", "bq_wb_wild_10S", "b_pstn_10S", "bq_pstn_10S", "b_asv5_10S",
                 "bq_asv5_10S", "b_inv_10S", "b_spec_wb", "b_spec_asv5", "bq_spec544", "b_rout_asv5", "b_rout_wild"]


class Trunk(nn.Module):
    """wav2vec2 (full, or the compressed 86.8M variant) up to the 12 tapped layer states."""

    def __init__(self, w2v, is_full, pos_mod=None, comp_layers=None, bridge_mod=None, autocast=True):
        super().__init__()
        self.w2v, self.is_full, self.autocast = w2v, is_full, autocast
        self.pos_mod, self.comp_layers, self.bridge_mod = pos_mod, comp_layers, bridge_mod

    def forward(self, b):
        w2v = self.w2v
        x = b.unsqueeze(1)
        for conv in w2v.feature_extractor.conv_layers:
            x = conv[0](x)
            x = F.layer_norm(x.transpose(-2, -1).float(), (512,), conv[2][1].weight.float(), conv[2][1].bias.float()).transpose(-2, -1).type_as(x)
            x = F.gelu(x)
        x = x.transpose(1, 2)
        x = F.layer_norm(x.float(), (512,), w2v.layer_norm.weight.float(), w2v.layer_norm.bias.float())
        x = w2v.post_extract_proj(x)
        ln_w, ln_b = w2v.encoder.layer_norm.weight.float(), w2v.encoder.layer_norm.bias.float()
        ac = torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast and b.is_cuda)
        if self.is_full:
            x = x + w2v.encoder.pos_conv(x.transpose(1, 2)).transpose(1, 2)
            cur = [F.layer_norm(x.float(), (1024,))]
            with ac:
                for l_idx, layer in enumerate(w2v.encoder.layers, start=1):
                    x = layer(x)
                    if l_idx in TAP_12:
                        cur.append(F.layer_norm(x.float(), (1024,), ln_w, ln_b) if l_idx == 24 else F.layer_norm(x.float(), (1024,)))
        else:
            x = x + self.pos_mod(x.transpose(1, 2)).transpose(1, 2)
            cur = [F.layer_norm(x.float(), (1024,))]
            with ac:
                for l_idx, layer in enumerate(self.comp_layers, start=1):
                    x = layer(x)
                    if l_idx in TAP_12:
                        cur.append(F.layer_norm(x.float(), (1024,)))
                x_br = self.bridge_mod(x)
                cur.append(F.layer_norm(x_br.float(), (1024,), ln_w, ln_b))
        return torch.stack(cur, dim=1)  # (B, 12, 201, 1024)


class IshikiDetector(nn.Module):
    def __init__(self, variant: str, weights: str, config: str, device="cuda"):
        super().__init__()
        self.is_full = variant == "318M"
        cfg = json.load(open(config))
        st = load_file(str(weights), device="cpu")
        m = ishiki_aasist.Model(None, device)
        if self.is_full:
            sd = {k[len("model."):]: v for k, v in st.items() if k.startswith("model.")}
            res = m.load_state_dict(sd, strict=False)
            # weight-norm pos_conv may be stored as weight_g/weight_v or folded; copy any remaining exact names
            params = dict(m.named_parameters())
            for k, v in sd.items():
                if k in params:
                    params[k].data.copy_(v)
            w2v = m.ssl_model.model
            trunk = Trunk(w2v, True)
        else:
            sd = {k[len("aasist."):]: v for k, v in st.items() if k.startswith("aasist.")}
            res = m.load_state_dict(sd, strict=False)
            w2v = m.ssl_model.model
            b_sd = {k[len("backbone."):]: v for k, v in st.items() if k.startswith("backbone.")}
            w2v.load_state_dict(b_sd, strict=False)
            wp = dict(w2v.named_parameters())
            for k, v in b_sd.items():
                if k in wp:
                    wp[k].data.copy_(v)
            pos_mod = im.TuckerPosConv1d(st["pos_conv.core"], st["pos_conv.U_time"], st["pos_conv.bias"])
            layers = nn.ModuleList()
            for l_i in range(22):
                H_keep = cfg["attn_cfg"][l_i][0]
                K_f = cfg["ffn_cfg"][l_i][0]
                p = f"layers.{l_i}."
                g = lambda n: (st[p + n + "_W"], st[p + n + "_b"]) if (p + n + "_W") in st else (st[p + n + "_U"], st[p + n + "_V"], st[p + n + "_b"])
                if K_f >= 4096:
                    mode, ffn = "full", (st[p + "fc1_W"], st[p + "fc1_b"], st[p + "fc2_W"], st[p + "fc2_b"])
                elif K_f == 0:
                    mode, ffn = "lin", (st[p + "lin_U"], st[p + "lin_V"], st[p + "lin_b"])
                else:
                    mode, ffn = "topk_res", (st[p + "fc1_W"], st[p + "fc1_b"], st[p + "fc2_W"], st[p + "res_U"], st[p + "res_V"], st[p + "comb_b"])
                layers.append(im.CompressedTransformerLayer(st[p + "ln1_w"], st[p + "ln1_b"], H_keep, g("qk"), g("v"), g("o"),
                                                            st[p + "ln2_w"], st[p + "ln2_b"], mode, ffn))
            bridge = im.Rank64Bridge(st["bridge.U"], st["bridge.V"], st["bridge.b"])
            w2v.encoder.pos_conv = pos_mod
            w2v.encoder.layers = layers
            trunk = Trunk(w2v, False, pos_mod, layers, bridge)
        self.load_report = res
        self.backend = m
        self.trunk = trunk
        for k in _HEAD_VECS:
            self.register_buffer(k, st[f"head.{k}"].float())
        self.scal = {k: float(st[f"head.{k}"].reshape(-1)[0].item()) for k in _HEAD_SCALARS}
        self.register_buffer("win400", torch.hann_window(400))
        self.register_buffer("win160", torch.hann_window(160))

    @staticmethod
    def normalise(b):
        return b / (b.abs().amax(dim=1, keepdim=True).clamp(min=0.15))

    def head(self, b, taps):
        s = self.scal
        B = b.size(0)
        z = lambda c=0.0: torch.zeros(B, device=b.device, dtype=torch.float32) + c
        out_wb_st, out_wb_wi = z(s["b_wb_10S"] + s["bq_wb_10S"]), z(s["b_wb_wild_10S"] + s["bq_wb_wild_10S"])
        out_pstn_l, out_pstn_q = z(s["b_pstn_10S"]), z(s["bq_pstn_10S"])
        out_asv5_l, out_asv5_q = z(s["b_asv5_10S"]), z(s["bq_asv5_10S"])
        out_inv_l, out_rasv5, out_rwild = z(s["b_inv_10S"]), z(s["b_rout_asv5"]), z(s["b_rout_wild"])

        stft_f = im.compute_c_stft_gpu(b, self.win400).float().clamp(-20.0, 20.0)
        spec_f = im.compute_spectra_stft_gpu(b, self.win400, self.win160).float().clamp(-20.0, 20.0)
        wav_frames = b[:, : 201 * 320].view(B, 201, 320)
        frame_e = torch.log(wav_frames.pow(2).mean(dim=-1) + 1e-8)
        z_e = (frame_e - frame_e.mean(dim=1, keepdim=True)) / (frame_e.std(dim=1, keepdim=True) + 1e-4)
        w_voiced = F.softmax(2.0 * z_e, dim=1).unsqueeze(-1)
        w_pause = F.softmax(-2.0 * z_e, dim=1).unsqueeze(-1)

        stsp = torch.cat([stft_f, spec_f], dim=1)
        out_rasv5 = out_rasv5 + stsp @ self.w_rout_asv5_stsp
        out_rwild = out_rwild + stsp @ self.w_rout_wild_stsp
        for p_pos in range(len(TAP_12)):
            st_l = torch.nan_to_num(taps[:, p_pos], 0.0, 0.0, 0.0)
            mu = st_l.mean(dim=1)
            sd_t = st_l.std(dim=1) + 1e-4
            st_cmvn = (st_l - mu.unsqueeze(1)) / sd_t.unsqueeze(1)
            d1 = st_cmvn[:, 1:, :] - st_cmvn[:, :-1, :]
            d2 = d1[:, 1:, :] - d1[:, :-1, :]
            s2 = st_cmvn[:, 2:, :] - st_cmvn[:, :-2, :]
            s4 = st_cmvn[:, 4:, :] - st_cmvn[:, :-4, :]
            d1_norm = d1 / (d1.std(dim=1, keepdim=True) + 1e-4)
            vp_diff = (w_voiced * st_cmvn).sum(dim=1) - (w_pause * st_cmvn).sum(dim=1)
            top_d1 = torch.log(torch.topk(d1.pow(2), k=30, dim=1)[0].mean(dim=1).sqrt() + 1e-4)
            lag1_ch = (st_cmvn * torch.roll(st_cmvn, shifts=1, dims=-1)).mean(dim=1)
            d1_ch = (d1_norm * torch.roll(d1_norm, shifts=1, dims=-1)).mean(dim=1)
            log_s4 = torch.log(s4.std(dim=1) + 1e-4)
            f7 = torch.cat([mu.clamp(-20, 20), torch.log(sd_t).clamp(-20, 20), torch.log(d1.std(1) + 1e-4).clamp(-20, 20),
                            torch.log(d2.std(1) + 1e-4).clamp(-20, 20), torch.log(s2.std(1) + 1e-4).clamp(-20, 20),
                            vp_diff.clamp(-20, 20), top_d1.clamp(-20, 20)], dim=1)
            f10 = torch.cat([f7, lag1_ch.clamp(-20, 20), d1_ch.clamp(-20, 20), log_s4.clamp(-20, 20)], dim=1)
            zp = F.relu((f10 - self.mu_quad_10S[p_pos]) * self.oinv_quad_10S[p_pos])
            zq = torch.log1p(zp * zp)
            out_rasv5 = out_rasv5 + f7 @ self.W_rout_asv5_7S[p_pos]
            out_rwild = out_rwild + f7 @ self.W_rout_wild_7S[p_pos]
            out_wb_st = out_wb_st + (f10 @ self.W_wb_10S[p_pos]) + (zq @ self.Wq_wb_10S[p_pos])
            out_wb_wi = out_wb_wi + (f10 @ self.W_wb_wild_10S[p_pos]) + (zq @ self.Wq_wb_wild_10S[p_pos])
            out_pstn_l = out_pstn_l + f10 @ self.W_pstn_10S[p_pos]
            out_pstn_q = out_pstn_q + zq @ self.Wq_pstn_10S[p_pos]
            out_asv5_l = out_asv5_l + f10 @ self.W_asv5_10S[p_pos]
            out_asv5_q = out_asv5_q + zq @ self.Wq_asv5_10S[p_pos]
            out_inv_l = out_inv_l + f10 @ self.W_inv_10S[p_pos]

        logits, hid = im.run_aasist_from_ssl(self.backend, taps[:, -1])
        w_s1 = -logits[:, 1].float()
        hst = torch.cat([hid.float().clamp(-20.0, 20.0), stft_f, spec_f], dim=1)
        qhst = torch.log1p(F.relu((hst - self.mu_h544) * self.oinv_h544).pow(2))
        sq_544 = (qhst @ self.wq_spec544) + s["bq_spec544"]
        sh_wb_lin = (hst @ self.w_spec_wb) + s["b_spec_wb"]
        sh_ps = sh_wb_lin
        sh_wb = sh_wb_lin + 0.25 * sq_544
        sh_asv5 = (hst @ self.w_spec_asv5) + s["b_spec_asv5"] + 0.15 * sq_544
        diff_e = stft_f[:, 33:62].mean(dim=1) - stft_f[:, 3:27].mean(dim=1)
        s_wb_st, s_wb_wi, s_pstn_l, s_pstn_q, s_asv5_l, s_asv5_q, s_inv_l = out_wb_st, out_wb_wi, out_pstn_l, out_pstn_q, out_asv5_l, out_asv5_q, out_inv_l
        r_asv5, r_wild = out_rasv5, out_rwild

        if self.is_full:
            bf_mask = torch.sigmoid(2.0 * (1.80 - s_inv_l))
            a5l = 0.35 * s_asv5_l + 0.65 * s_inv_l - 0.50 * bf_mask * F.relu(s_asv5_l - s_inv_l - 0.50)
            a5q = (1.0 - 0.45 * bf_mask) * s_asv5_q
            psl = 0.90 * s_pstn_l + 0.10 * s_inv_l - 0.35 * bf_mask * F.relu(s_pstn_l - s_inv_l - 0.50)
            g_wild = torch.sigmoid(2.0 * (r_wild - 2.20))
            g_asv5 = torch.sigmoid(4.0 * (r_asv5 - 0.45))
            g_pstn = (1.0 - g_asv5) * torch.sigmoid(12.0 * (-1.52 - diff_e))
            g_wb = torch.clamp(1.0 - g_asv5 - g_pstn, min=0.0)
            sc_pstn = (0.08 * w_s1 + 0.16 * sh_ps + psl + s_pstn_q) * 1.3467 - 1.9500
            sc_asv5 = (0.04 * w_s1 + 0.10 * sh_asv5 + a5l + a5q) * 1.3500 + 0.8000
            sc_wb = (1.0 - g_wild) * ((0.16 * w_s1 + 0.19 * sh_wb + 0.84 * s_wb_st) * 1.1905) + g_wild * ((0.25 * w_s1 + 0.22 * sh_wb + 0.72 * s_wb_wi) * 1.3889)
            return g_wb * sc_wb + g_pstn * sc_pstn + g_asv5 * sc_asv5

        bf_a5 = torch.sigmoid(2.0 * (4.50 - s_inv_l))
        a5l = 0.20 * s_asv5_l + 0.80 * s_inv_l - 0.50 * bf_a5 * F.relu(s_asv5_l - s_inv_l - 0.50)
        a5q = (1.0 - 0.45 * bf_a5) * s_asv5_q
        bf_ps = torch.sigmoid(2.0 * (3.50 - s_inv_l))
        psl = 0.90 * s_pstn_l + 0.10 * s_inv_l - 0.35 * bf_ps * F.relu(s_pstn_l - s_inv_l - 0.50)
        g_wild = torch.sigmoid(2.0 * (r_wild - 2.20))
        g_asv5 = torch.sigmoid(4.0 * (r_asv5 - 0.45))
        g_pstn = (1.0 - g_asv5) * torch.sigmoid(12.0 * (-1.52 - diff_e))
        g_wb = torch.clamp(1.0 - g_asv5 - g_pstn, min=0.0)
        sc_pstn = (0.10 * w_s1 + 0.16 * sh_ps + psl + s_pstn_q) * 1.3467 - 1.9500
        sc_asv5 = (0.04 * w_s1 + 0.10 * sh_asv5 + a5l + a5q) * 1.3500 + 0.8000
        sc_wb = (1.0 - g_wild) * ((0.06 * w_s1 + 0.10 * sh_wb + 0.88 * s_wb_st) * 1.1905) + g_wild * ((0.22 * w_s1 + 0.19 * sh_wb + 0.72 * s_wb_wi) * 1.3889)
        return g_wb * sc_wb + g_pstn * sc_pstn + g_asv5 * sc_asv5

    @torch.inference_mode()
    def forward(self, wav):
        """wav: (B, 64600) float32 raw window -> upstream score (higher = spoof)."""
        b = self.normalise(wav)
        return self.head(b, self.trunk(b))
