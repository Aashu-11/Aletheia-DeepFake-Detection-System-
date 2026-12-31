# Vendored from ishiki-labs/ishiki-deepfake-0.5 (MIT): runtime/eval_full_dataset.py (wav2vec2 trunk,
# run_aasist_from_ssl, compute_c_stft_gpu), runtime/eval_full_v10.py (compute_spectra_stft_gpu),
# runtime/compressed_modules.py. Code unchanged; unused upstream imports (edits, models) dropped.
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransposeLast(nn.Module):
    def forward(self, x): return x.transpose(-2, -1)

class SamePad(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.remove = 1 if kernel_size % 2 == 0 else 0
    def forward(self, x):
        return x[:, :, :-self.remove] if self.remove > 0 else x

class FastFairseqSelfAttention(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class FastFairseqEncoderLayer(nn.Module):
    def __init__(self, embed_dim=1024, ffn_dim=4096, num_heads=16):
        super().__init__()
        self.self_attn = FastFairseqSelfAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        r = x
        x = F.layer_norm(x.float(), (1024,), self.self_attn_layer_norm.weight.float(), self.self_attn_layer_norm.bias.float()).type_as(r)
        x = r + self.self_attn(x)
        r = x
        x = F.layer_norm(x.float(), (1024,), self.final_layer_norm.weight.float(), self.final_layer_norm.bias.float()).type_as(r)
        x = r + self.fc2(F.gelu(self.fc1(x)))
        return x

class FastFairseqWav2Vec2(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2
        blocks = []
        in_d = 1
        for out_d, k, s in cfg:
            blocks.append(nn.Sequential(
                nn.Conv1d(in_d, out_d, k, stride=s, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(TransposeLast(), nn.LayerNorm(out_d, elementwise_affine=True), TransposeLast()),
                nn.GELU(),
            ))
            in_d = out_d
        self.feature_extractor = nn.Module()
        self.feature_extractor.conv_layers = nn.ModuleList(blocks)
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 1024)
        self.encoder = nn.Module()
        pos_conv = nn.Conv1d(1024, 1024, kernel_size=128, padding=64, groups=16)
        pos_conv = nn.utils.weight_norm(pos_conv, name='weight', dim=2)
        self.encoder.pos_conv = nn.Sequential(pos_conv, SamePad(128), nn.GELU())
        self.encoder.layers = nn.ModuleList([FastFairseqEncoderLayer() for _ in range(24)])
        self.encoder.layer_norm = nn.LayerNorm(1024)

    def forward(self, source, mask=False, features_only=True):
        x = source.unsqueeze(1)
        for conv in self.feature_extractor.conv_layers:
            x = conv[0](x)
            x = F.layer_norm(x.transpose(-2, -1).float(), (512,), conv[2][1].weight.float(), conv[2][1].bias.float()).transpose(-2, -1).type_as(x)
            x = F.gelu(x)
        x = x.transpose(1, 2)
        x = F.layer_norm(x.float(), (512,), self.layer_norm.weight.float(), self.layer_norm.bias.float())
        x = self.post_extract_proj(x)
        x = x + self.encoder.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            for layer in self.encoder.layers:
                x = layer(x)
        x = F.layer_norm(x.float(), (1024,), self.encoder.layer_norm.weight.float(), self.encoder.layer_norm.bias.float())
        return {'x': x}

def run_aasist_from_ssl(model, ssl_feat):
    x = model.LL(ssl_feat)
    x = x.transpose(1, 2).unsqueeze(dim=1)
    x = F.max_pool2d(x, (3, 3))
    x = model.first_bn(x)
    x = model.selu(x)
    x = model.encoder(x)
    x = model.first_bn1(x)
    x = model.selu(x)
    w = model.attention(x)
    w1 = F.softmax(w, dim=-1)
    m_s = torch.sum(x * w1, dim=-1)
    e_S = m_s.transpose(1, 2) + model.pos_S
    gat_S = model.GAT_layer_S(e_S)
    out_S = model.pool_S(gat_S)
    w2 = F.softmax(w, dim=-2)
    m1 = torch.sum(x * w2, dim=-2)
    e_T = m1.transpose(1, 2)
    gat_T = model.GAT_layer_T(e_T)
    out_T = model.pool_T(gat_T)
    out_T1, out_S1, master1 = model.HtrgGAT_layer_ST11(out_T, out_S, master=model.master1)
    out_S1 = model.pool_hS1(out_S1)
    out_T1 = model.pool_hT1(out_T1)
    out_T_aug, out_S_aug, master_aug = model.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
    out_T1 = out_T1 + out_T_aug
    out_S1 = out_S1 + out_S_aug
    master1 = master1 + master_aug
    out_T2, out_S2, master2 = model.HtrgGAT_layer_ST21(out_T, out_S, master=model.master2)
    out_S2 = model.pool_hS2(out_S2)
    out_T2 = model.pool_hT2(out_T2)
    out_T_aug, out_S_aug, master_aug = model.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
    out_T2 = out_T2 + out_T_aug
    out_S2 = out_S2 + out_S_aug
    master2 = master2 + master_aug
    out_T = torch.max(out_T1, out_T2)
    out_S = torch.max(out_S1, out_S2)
    master = torch.max(master1, master2)
    T_max, _ = torch.max(torch.abs(out_T), dim=1)
    T_avg = torch.mean(out_T, dim=1)
    S_max, _ = torch.max(torch.abs(out_S), dim=1)
    S_avg = torch.mean(out_S, dim=1)
    last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
    logits = model.out_layer(last_hidden)
    return logits, last_hidden


def compute_c_stft_gpu(wav_batch, win):
    rms = torch.sqrt(torch.mean(wav_batch ** 2, dim=-1, keepdim=True) + 1e-8)
    w = wav_batch / rms
    spec = torch.stft(w, n_fft=512, hop_length=160, win_length=400, window=win, center=False, return_complex=True)[:, 1:257, :400]
    mag = torch.view_as_real(spec).norm(dim=-1)
    log_mag = torch.log(mag.view(w.size(0), 64, 4, 400).mean(dim=2) + 1e-5)
    log_mag = (log_mag - log_mag.mean(dim=(-2, -1), keepdim=True)) / (log_mag.std(dim=(-2, -1), keepdim=True) + 1e-5)
    return torch.cat([log_mag.mean(dim=-1), log_mag.std(dim=-1)], dim=1)


def compute_spectra_stft_gpu(b, win400, win160):
    b_pre = torch.cat([b[:, :1], b[:, 1:] - 0.97 * b[:, :-1]], dim=1)
    S1 = torch.view_as_real(torch.stft(b_pre, n_fft=512, hop_length=160, win_length=400, window=win400, return_complex=True)).norm(dim=-1)
    S1_log = torch.log(S1[:, :256, :] + 1e-5).view(b.size(0), 64, 4, -1).mean(dim=2)
    S1_fcmvn = S1_log - S1_log.mean(dim=1, keepdim=True)
    dS1 = S1_fcmvn[:, :, 1:] - S1_fcmvn[:, :, :-1]
    S2 = torch.view_as_real(torch.stft(b_pre, n_fft=256, hop_length=80, win_length=160, window=win160, return_complex=True)).norm(dim=-1)
    S2_log = torch.log(S2[:, :128, :] + 1e-5).view(b.size(0), 32, 4, -1).mean(dim=2)
    S2_fcmvn = S2_log - S2_log.mean(dim=1, keepdim=True)
    dS2 = S2_fcmvn[:, :, 1:] - S2_fcmvn[:, :, :-1]
    return torch.cat([
        S1_fcmvn.mean(dim=-1),
        S1_fcmvn.std(dim=-1),
        torch.log(dS1.std(dim=-1) + 1e-4),
        S2_fcmvn.std(dim=-1),
        torch.log(dS2.std(dim=-1) + 1e-4),
    ], dim=1).clamp(-20.0, 20.0)



class TuckerPosConv1d(nn.Module):
    '''16-group temporal convolution factorized via mode-3 Tucker SVD: (1024, 64, r_t) core + (16, 128, r_t) temporal basis.'''
    def __init__(self, core, U_time, bias):
        super().__init__()
        self.core   = nn.Parameter(core)   # (1024, 64, r_t)
        self.U_time = nn.Parameter(U_time) # (16, 128, r_t)
        self.bias   = nn.Parameter(bias)   # (1024,)

    def forward(self, x):
        # x: (B, 1024, T)
        W = torch.einsum('gik,gjk->gij', self.core.view(16, 64*64, -1), self.U_time).reshape(1024, 64, 128)
        out = F.conv1d(x, W.type_as(x), self.bias.type_as(x), padding=64, groups=16)[:, :, :-1]
        return F.gelu(out)

class CompressedTransformerLayer(nn.Module):
    def __init__(self, ln1_w, ln1_b, H_keep, qk_factors, v_factors, o_factors, ln2_w, ln2_b, ffn_mode, ffn_factors):
        super().__init__()
        self.H_keep = H_keep
        self.D_h = H_keep * 64
        self.ln1_w = nn.Parameter(ln1_w)
        self.ln1_b = nn.Parameter(ln1_b)

        if len(qk_factors) == 2:
            self.qk_is_lr = False
            self.qk_W = nn.Parameter(qk_factors[0])
            self.qk_b = nn.Parameter(qk_factors[1])
        else:
            self.qk_is_lr = True
            self.qk_U = nn.Parameter(qk_factors[0])
            self.qk_V = nn.Parameter(qk_factors[1])
            self.qk_b = nn.Parameter(qk_factors[2])

        if len(v_factors) == 2:
            self.v_is_lr = False
            self.v_W = nn.Parameter(v_factors[0])
            self.v_b = nn.Parameter(v_factors[1])
        else:
            self.v_is_lr = True
            self.v_U = nn.Parameter(v_factors[0])
            self.v_V = nn.Parameter(v_factors[1])
            self.v_b = nn.Parameter(v_factors[2])

        if len(o_factors) == 2:
            self.o_is_lr = False
            self.o_W = nn.Parameter(o_factors[0])
            self.o_b = nn.Parameter(o_factors[1])
        else:
            self.o_is_lr = True
            self.o_U = nn.Parameter(o_factors[0])
            self.o_V = nn.Parameter(o_factors[1])
            self.o_b = nn.Parameter(o_factors[2])

        self.ln2_w = nn.Parameter(ln2_w)
        self.ln2_b = nn.Parameter(ln2_b)
        self.ffn_mode = ffn_mode
        if ffn_mode == 'full':
            self.fc1_W = nn.Parameter(ffn_factors[0])
            self.fc1_b = nn.Parameter(ffn_factors[1])
            self.fc2_W = nn.Parameter(ffn_factors[2])
            self.fc2_b = nn.Parameter(ffn_factors[3])
        elif ffn_mode == 'lin':
            self.lin_U = nn.Parameter(ffn_factors[0])
            self.lin_V = nn.Parameter(ffn_factors[1])
            self.lin_b = nn.Parameter(ffn_factors[2])
        elif ffn_mode == 'topk_res':
            self.fc1_W = nn.Parameter(ffn_factors[0])
            self.fc1_b = nn.Parameter(ffn_factors[1])
            self.fc2_W = nn.Parameter(ffn_factors[2])
            self.res_U = nn.Parameter(ffn_factors[3])
            self.res_V = nn.Parameter(ffn_factors[4])
            self.comb_b = nn.Parameter(ffn_factors[5])

    def forward(self, x):
        B, T, _ = x.shape
        ln1 = F.layer_norm(x.float(), (1024,), self.ln1_w.float(), self.ln1_b.float()).type_as(x)
        if self.qk_is_lr:
            qk = F.linear(F.linear(ln1, self.qk_V.type_as(x)), self.qk_U.type_as(x), self.qk_b.type_as(x))
        else:
            qk = F.linear(ln1, self.qk_W.type_as(x), self.qk_b.type_as(x))
        q, k = qk[:, :, :self.D_h], qk[:, :, self.D_h:]

        if self.v_is_lr:
            v = F.linear(F.linear(ln1, self.v_V.type_as(x)), self.v_U.type_as(x), self.v_b.type_as(x))
        else:
            v = F.linear(ln1, self.v_W.type_as(x), self.v_b.type_as(x))

        q = q.view(B, T, self.H_keep, 64).transpose(1, 2)
        k = k.view(B, T, self.H_keep, 64).transpose(1, 2)
        v = v.view(B, T, self.H_keep, 64).transpose(1, 2)
        at = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, self.D_h)

        if self.o_is_lr:
            attn_out = F.linear(F.linear(at, self.o_V.type_as(x)), self.o_U.type_as(x), self.o_b.type_as(x))
        else:
            attn_out = F.linear(at, self.o_W.type_as(x), self.o_b.type_as(x))
        xmid = x + attn_out

        ln2 = F.layer_norm(xmid.float(), (1024,), self.ln2_w.float(), self.ln2_b.float()).type_as(xmid)
        if self.ffn_mode == 'full':
            ffn_out = F.linear(F.gelu(F.linear(ln2, self.fc1_W.type_as(xmid), self.fc1_b.type_as(xmid))), self.fc2_W.type_as(xmid), self.fc2_b.type_as(xmid))
        elif self.ffn_mode == 'lin':
            ffn_out = F.linear(F.linear(ln2, self.lin_V.type_as(xmid)), self.lin_U.type_as(xmid), self.lin_b.type_as(xmid))
        elif self.ffn_mode == 'topk_res':
            h = F.gelu(F.linear(ln2, self.fc1_W.type_as(xmid), self.fc1_b.type_as(xmid)))
            ffn_out = F.linear(h, self.fc2_W.type_as(xmid)) + F.linear(F.linear(ln2, self.res_V.type_as(xmid)), self.res_U.type_as(xmid), self.comb_b.type_as(xmid))
        return xmid + ffn_out

class Rank64Bridge(nn.Module):
    def __init__(self, U, V, b):
        super().__init__()
        self.U = nn.Parameter(U)
        self.V = nn.Parameter(V)
        self.b = nn.Parameter(b)

    def forward(self, x):
        ln = F.layer_norm(x.float(), (1024,)).type_as(x)
        return x + F.linear(F.linear(ln, self.V.type_as(x)), self.U.type_as(x), self.b.type_as(x))
