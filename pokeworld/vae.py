"""Latents <-> frames.

Encoder: the frozen Wan 2.2 VAE (TI2V-5B, diffusers), standardized with its latent mean / std. A frame stream is encoded
in chunks of 1025 frames that share their boundary frame (the causal VAE groups frames 1, 4, 4, ...: latent 0 <- frame 0,
latent k <- frames 4k-3 .. 4k), stored as float16.
Decoder: TAEHV (Boer Bohan, 2025) fine-tuned on our frames, one display frame per tick (the last of its four), decoded in
windows of 56 ticks with 8 ticks of context, 12 sequences per call.
"""
import numpy as np
import torch

WAN22 = 'Wan-AI/Wan2.2-TI2V-5B-Diffusers'
CHUNK = 1025


class Encoder:
    def __init__(self, device='cuda'):
        from diffusers import AutoencoderKLWan
        self.vae = AutoencoderKLWan.from_pretrained(WAN22, subfolder='vae', torch_dtype=torch.float32)
        self.vae = self.vae.to(device).eval().requires_grad_(False)
        cfg, self.device = self.vae.config, device
        self.mean = torch.tensor(cfg.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(cfg.latents_std, device=device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode_chunk(self, frames):
        """(n, 160, 240, 3) uint8 -> (1 + (n - 1) // 4, 48, 10, 15) float16."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device).permute(0, 3, 1, 2)[None].float() / 127.5 - 1.0
        z = self.vae.encode(x.permute(0, 2, 1, 3, 4)).latent_dist.mode()     # (1, 3, n, H, W), as encoded for the paper
        return ((z - self.mean) / self.std)[0].permute(1, 0, 2, 3).to(torch.float16).cpu().numpy()

    def encode(self, n, frame):
        """A stream of n frames (frame(i) -> (160, 240, 3) uint8) -> latents (1 + (n - 1) // 4, 48, 10, 15) float16."""
        used = 1 + (n - 1) // 4 * 4
        out = []
        for i, s in enumerate(range(0, max(used - 1, 1), CHUNK - 1)):
            z = self.encode_chunk(np.stack([frame(f) for f in range(s, min(s + CHUNK, used))]))
            out.append(z if i == 0 else z[1:])                       # the shared boundary frame's latent once
        return np.concatenate(out)


def decoder(path, device='cuda'):
    from taehv import TAEHV
    t = TAEHV(None, arch_variant='super', latent_channels=48, patch_size=2)
    t.load_state_dict(torch.load(path, map_location=device))
    return t.to(device).float().eval()


@torch.no_grad()
def decode(dec, latents, window=56, context=8, rows=12):
    """latents (N, T, 48, 10, 15) (array or CUDA tensor) -> (N, T, 160, 240, 3) uint8 on the host."""
    x_all = latents if torch.is_tensor(latents) else torch.from_numpy(np.asarray(latents, np.float32))
    n, t = x_all.shape[:2]
    out = np.zeros((n, t, 160, 240, 3), np.uint8)
    for b in range(0, n, rows):
        for s in range(0, t, window):
            a = max(0, s - context)
            x = x_all[b:b + rows, a:s + window].float().contiguous().cuda()
            px = dec.decode_video(x, parallel=True, show_progress_bar=False)
            per = px.shape[1] / x.shape[1]
            idx = [min(px.shape[1] - 1, int(round((i + 1) * per)) - 1) for i in range(x.shape[1])]
            sel = px[:, idx[s - a:]].permute(0, 1, 3, 4, 2)
            out[b:b + rows, s:s + window] = (sel * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return out
