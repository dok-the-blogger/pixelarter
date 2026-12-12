"""Differentiable structural and perceptual palette-aware RGB loss for pixel-art restoration."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_NEIGHBOR_SHIFTS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def srgb_to_oklab(rgb: torch.Tensor, delta: float = 1e-7) -> torch.Tensor:
    """Convert sRGB tensor (..., 3) in [0, 1] to Oklab smoothly across all real inputs.

    Uses a C^infinity odd cube-root approximation u * (u^2 + delta)^(-1/3) so gradients
    remain finite and strictly non-vanishing at pure black (0, 0, 0) and on unconstrained
    residual training outputs slightly outside [0, 1].
    """
    safe_hi = rgb.clamp(min=0.04045)
    lin = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((safe_hi + 0.055) / 1.055).pow(2.4),
    )
    r, g, b = lin.unbind(dim=-1)
    l_lms = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_lms = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_lms = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    lms = torch.stack((l_lms, m_lms, s_lms), dim=-1)
    lms_c = lms * (lms.square() + delta).pow(-1.0 / 3.0)
    l_, m_, s_ = lms_c.unbind(dim=-1)
    lightness = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a_chan = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_chan = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.stack((lightness, a_chan, b_chan), dim=-1)


def charbonnier_vec(diff: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Zero-anchored smooth L1 Euclidean norm over the trailing channel axis."""
    return (diff.square().sum(dim=-1) + eps * eps).sqrt() - eps


def target_isolation_map(tgt_ok_bhwc: torch.Tensor, contrast_ref: float = 0.20) -> torch.Tensor:
    """Compute 8-neighbor Oklab isolation score in [0, 1] from detached clean target patches."""
    b, h, w, _ = tgt_ok_bhwc.shape
    if h <= 1 and w <= 1:
        return torch.zeros((b, h, w), device=tgt_ok_bhwc.device, dtype=tgt_ok_bhwc.dtype)
    x = tgt_ok_bhwc.detach().permute(0, 3, 1, 2)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    neighbors = torch.stack(
        [padded[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy, dx in _NEIGHBOR_SHIFTS],
        dim=1,
    )
    mean_contrast = (
        (neighbors - x.unsqueeze(1)).square().sum(dim=2).clamp(min=0.0).sqrt().mean(dim=1)
    )
    return (mean_contrast / contrast_ref).clamp(0.0, 1.0).square()


def true_single_pixel_isolation_map(
    tgt_ok_bhwc: torch.Tensor, contrast_ref: float = 0.12
) -> torch.Tensor:
    """True 1px isolation score in [0, 1]: 1 on isolated 1px dots, 0 on multi-pixel cluster edges.

    Uses the minimum Oklab distance across all 8 neighbors rather than the mean, so high-contrast
    contour edges (which share exact color with >=1 neighbor, min distance == 0) remain subject to
    palette anti-mud anchoring (`pal_gate = 1`), while true isolated 1px accents (`min > 0`) stay
    protected (`pal_gate = 0`) and receive full salience boost.
    """
    b, h, w, _ = tgt_ok_bhwc.shape
    if h <= 1 and w <= 1:
        return torch.zeros((b, h, w), device=tgt_ok_bhwc.device, dtype=tgt_ok_bhwc.dtype)
    x = tgt_ok_bhwc.detach().permute(0, 3, 1, 2)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    neighbors = torch.stack(
        [padded[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy, dx in _NEIGHBOR_SHIFTS],
        dim=1,
    )
    min_contrast = (
        (neighbors - x.unsqueeze(1)).square().sum(dim=2).clamp(min=0.0).sqrt().amin(dim=1)
    )
    return (min_contrast / contrast_ref).clamp(0.0, 1.0).square()


class StructuralPixelartLoss(nn.Module):
    """Structural loss preserving discrete colors, sharp 1px details, and dithering patterns.

    Satisfies L(T, T) == 0 and grad L(T, T) == 0 for every clean target T, including
    authorial single-pixel details (pupils, specular highlights, punctuation) whose color
    appears only once in the artwork.
    """

    def __init__(
        self,
        *,
        pair_weight: float = 0.75,
        palette_weight: float = 0.20,
        detail_salience_boost: float = 3.0,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.pair_weight = pair_weight
        self.palette_weight = palette_weight
        self.detail_salience_boost = detail_salience_boost
        self.eps = eps

    def _isolation_map(self, t_ok: torch.Tensor) -> torch.Tensor:
        return target_isolation_map(t_ok)

    def _pair_term(
        self,
        pred_rgb_diff: torch.Tensor,
        tgt_rgb_diff: torch.Tensor,
        pred_ok_diff: torch.Tensor,
        tgt_ok_diff: torch.Tensor,
    ) -> torch.Tensor:
        if pred_rgb_diff.numel() == 0:
            return pred_rgb_diff.new_zeros(())
        rgb_err = charbonnier_vec(pred_rgb_diff - tgt_rgb_diff, self.eps).mean()
        ok_err = charbonnier_vec(pred_ok_diff - tgt_ok_diff, self.eps).mean()
        return 0.5 * (rgb_err + ok_err)

    def _compute_pair_and_palette(
        self,
        p_bhwc: torch.Tensor,
        t_bhwc: torch.Tensor,
        p_ok: torch.Tensor,
        t_ok: torch.Tensor,
        iso: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, w, _ = p_bhwc.shape
        p1_terms: list[torch.Tensor] = []
        if w >= 2:
            p1_terms.append(
                self._pair_term(
                    p_bhwc[:, :, 1:] - p_bhwc[:, :, :-1],
                    t_bhwc[:, :, 1:] - t_bhwc[:, :, :-1],
                    p_ok[:, :, 1:] - p_ok[:, :, :-1],
                    t_ok[:, :, 1:] - t_ok[:, :, :-1],
                )
            )
        if h >= 2:
            p1_terms.append(
                self._pair_term(
                    p_bhwc[:, 1:, :] - p_bhwc[:, :-1, :],
                    t_bhwc[:, 1:, :] - t_bhwc[:, :-1, :],
                    p_ok[:, 1:, :] - p_ok[:, :-1, :],
                    t_ok[:, 1:, :] - t_ok[:, :-1, :],
                )
            )
        if h >= 2 and w >= 2:
            p1_terms.append(
                self._pair_term(
                    p_bhwc[:, 1:, 1:] - p_bhwc[:, :-1, :-1],
                    t_bhwc[:, 1:, 1:] - t_bhwc[:, :-1, :-1],
                    p_ok[:, 1:, 1:] - p_ok[:, :-1, :-1],
                    t_ok[:, 1:, 1:] - t_ok[:, :-1, :-1],
                )
            )
            p1_terms.append(
                self._pair_term(
                    p_bhwc[:, 1:, :-1] - p_bhwc[:, :-1, 1:],
                    t_bhwc[:, 1:, :-1] - t_bhwc[:, :-1, 1:],
                    p_ok[:, 1:, :-1] - p_ok[:, :-1, 1:],
                    t_ok[:, 1:, :-1] - t_ok[:, :-1, 1:],
                )
            )
        l_pair1 = torch.stack(p1_terms).mean() if p1_terms else p_bhwc.new_zeros(())

        p2_terms: list[torch.Tensor] = []
        if w >= 3:
            p2_terms.append(
                self._pair_term(
                    p_bhwc[:, :, 2:] - p_bhwc[:, :, :-2],
                    t_bhwc[:, :, 2:] - t_bhwc[:, :, :-2],
                    p_ok[:, :, 2:] - p_ok[:, :, :-2],
                    t_ok[:, :, 2:] - t_ok[:, :, :-2],
                )
            )
        if h >= 3:
            p2_terms.append(
                self._pair_term(
                    p_bhwc[:, 2:, :] - p_bhwc[:, :-2, :],
                    t_bhwc[:, 2:, :] - t_bhwc[:, :-2, :],
                    p_ok[:, 2:, :] - p_ok[:, :-2, :],
                    t_ok[:, 2:, :] - t_ok[:, :-2, :],
                )
            )
        l_pair2 = torch.stack(p2_terms).mean() if p2_terms else p_bhwc.new_zeros(())
        l_pair = 0.7 * l_pair1 + 0.3 * l_pair2 if p2_terms else l_pair1

        p_flat = p_ok.reshape(b, h * w, 3)
        t_flat = t_ok.reshape(b, h * w, 3)
        dist_sq = (p_flat.unsqueeze(2) - t_flat.unsqueeze(1)).square().sum(dim=-1)
        min_dist = (dist_sq.amin(dim=-1) + self.eps * self.eps).sqrt() - self.eps
        pal_gate = (1.0 - iso).reshape(b, h * w)
        l_pal = (pal_gate * min_dist).mean()
        return l_pair, l_pal

    def _pixel_term(
        self,
        p_bhwc: torch.Tensor,
        t_bhwc: torch.Tensor,
        p_ok: torch.Tensor,
        t_ok: torch.Tensor,
        salience: torch.Tensor,
    ) -> torch.Tensor:
        pix_rgb = charbonnier_vec(p_bhwc - t_bhwc, self.eps)
        pix_ok = charbonnier_vec(p_ok - t_ok, self.eps)
        return (salience * (0.5 * pix_rgb + 0.5 * pix_ok)).mean()

    def forward_with_components(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float()
            target_f = target.detach().float()
            p_bhwc = pred_f.permute(0, 2, 3, 1)
            t_bhwc = target_f.permute(0, 2, 3, 1)
            p_ok = srgb_to_oklab(p_bhwc)
            t_ok = srgb_to_oklab(t_bhwc).detach()

            iso = self._isolation_map(t_ok)
            salience = 1.0 + self.detail_salience_boost * iso

            l_pixel = self._pixel_term(p_bhwc, t_bhwc, p_ok, t_ok, salience)
            l_pair, l_pal = self._compute_pair_and_palette(p_bhwc, t_bhwc, p_ok, t_ok, iso)

            total = l_pixel + self.pair_weight * l_pair + self.palette_weight * l_pal
            raw_mse = F.mse_loss(pred_f.detach(), target_f).item()
            components = {
                "pixel": float(l_pixel.detach().item()),
                "pair": float(l_pair.detach().item()),
                "pal": float(l_pal.detach().item()),
                "mse": float(raw_mse),
            }
            return total, components

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total, _ = self.forward_with_components(pred, target)
        return total


class HybridStructuralPixelartLoss(StructuralPixelartLoss):
    """Hybrid MSE + structural regularizer (`structural_v2`)."""

    def __init__(
        self,
        *,
        pair_weight: float = 0.09,
        palette_weight: float = 0.02,
        detail_salience_boost: float = 1.5,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(
            pair_weight=pair_weight,
            palette_weight=palette_weight,
            detail_salience_boost=detail_salience_boost,
            eps=eps,
        )

    def _pixel_term(
        self,
        p_bhwc: torch.Tensor,
        t_bhwc: torch.Tensor,
        p_ok: torch.Tensor,
        t_ok: torch.Tensor,
        salience: torch.Tensor,
    ) -> torch.Tensor:
        del p_ok, t_ok
        rgb_mse = (p_bhwc - t_bhwc).square().mean(dim=-1)
        return (salience * rgb_mse).mean()


class CraftStructuralPixelartLoss(StructuralPixelartLoss):
    """Stage 6 hybrid MSE + Oklab Charbonnier + stronger structural/palette anchor (`structural_v3`)."""

    def __init__(
        self,
        *,
        rgb_mse_weight: float = 0.75,
        oklab_charb_weight: float = 0.10,
        pair_weight: float = 0.15,
        palette_weight: float = 0.05,
        detail_salience_boost: float = 1.5,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(
            pair_weight=pair_weight,
            palette_weight=palette_weight,
            detail_salience_boost=detail_salience_boost,
            eps=eps,
        )
        self.rgb_mse_weight = rgb_mse_weight
        self.oklab_charb_weight = oklab_charb_weight

    def _isolation_map(self, t_ok: torch.Tensor) -> torch.Tensor:
        return true_single_pixel_isolation_map(t_ok)

    def _pixel_term(
        self,
        p_bhwc: torch.Tensor,
        t_bhwc: torch.Tensor,
        p_ok: torch.Tensor,
        t_ok: torch.Tensor,
        salience: torch.Tensor,
    ) -> torch.Tensor:
        rgb_mse = (p_bhwc - t_bhwc).square().mean(dim=-1)
        ok_charb = charbonnier_vec(p_ok - t_ok, self.eps)
        return (
            salience * (self.rgb_mse_weight * rgb_mse + self.oklab_charb_weight * ok_charb)
        ).mean()


class CraftFlatCoherentLoss(CraftStructuralPixelartLoss):
    """Stage 7 loss (`structural_v4`): Stage 6 structural core + micro-scale flat-fill anti-dust anchor.

    Adds a tight micro-Charbonnier (`flat_eps = 2e-4`) coherence penalty strictly across adjacent
    4-neighbor pairs that share the exact same ground-truth color (`t_a == t_b`). Across any real
    contour edge, checkerboard dither cell, or isolated 1px star/highlight (`t_a != t_b`), the
    flatness mask vanishes identically (`0`), while subtle 2..5 RGB near-tone chatter inside flat
    fills receives a crisp L1-like pull toward uniform color before palette quantization.
    """

    def __init__(
        self,
        *,
        rgb_mse_weight: float = 0.75,
        oklab_charb_weight: float = 0.10,
        pair_weight: float = 0.15,
        palette_weight: float = 0.05,
        flat_coherence_weight: float = 0.08,
        flat_eps: float = 2e-4,
        detail_salience_boost: float = 1.5,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(
            rgb_mse_weight=rgb_mse_weight,
            oklab_charb_weight=oklab_charb_weight,
            pair_weight=pair_weight,
            palette_weight=palette_weight,
            detail_salience_boost=detail_salience_boost,
            eps=eps,
        )
        self.flat_coherence_weight = flat_coherence_weight
        self.flat_eps = flat_eps

    def _flat_pair_term(
        self,
        pred_rgb_diff: torch.Tensor,
        pred_ok_diff: torch.Tensor,
        tgt_rgb_a: torch.Tensor,
        tgt_rgb_b: torch.Tensor,
    ) -> torch.Tensor:
        if pred_rgb_diff.numel() == 0:
            return pred_rgb_diff.new_zeros(())
        flat_mask = (tgt_rgb_a == tgt_rgb_b).all(dim=-1).to(dtype=pred_rgb_diff.dtype)
        ok_micro = charbonnier_vec(pred_ok_diff, self.flat_eps)
        rgb_micro = charbonnier_vec(pred_rgb_diff, self.flat_eps)
        return (flat_mask * (ok_micro + 0.5 * rgb_micro)).mean()

    def _compute_pair_and_palette(
        self,
        p_bhwc: torch.Tensor,
        t_bhwc: torch.Tensor,
        p_ok: torch.Tensor,
        t_ok: torch.Tensor,
        iso: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l_pair_base, l_pal = super()._compute_pair_and_palette(p_bhwc, t_bhwc, p_ok, t_ok, iso)
        _, h, w, _ = p_bhwc.shape
        flat_terms: list[torch.Tensor] = []
        if w >= 2:
            flat_terms.append(
                self._flat_pair_term(
                    p_bhwc[:, :, 1:] - p_bhwc[:, :, :-1],
                    p_ok[:, :, 1:] - p_ok[:, :, :-1],
                    t_bhwc[:, :, 1:],
                    t_bhwc[:, :, :-1],
                )
            )
        if h >= 2:
            flat_terms.append(
                self._flat_pair_term(
                    p_bhwc[:, 1:, :] - p_bhwc[:, :-1, :],
                    p_ok[:, 1:, :] - p_ok[:, :-1, :],
                    t_bhwc[:, 1:, :],
                    t_bhwc[:, :-1, :],
                )
            )
        if not flat_terms or self.pair_weight <= 0.0:
            return l_pair_base, l_pal
        l_flat = torch.stack(flat_terms).mean()
        # Fold scaled flat coherence into l_pair so total == l_pixel + pair_weight * l_pair + ...
        # while preserving the bounded {"pixel", "pair", "pal", "mse"} timing schema keys.
        l_pair_combined = l_pair_base + (self.flat_coherence_weight / self.pair_weight) * l_flat
        return l_pair_combined, l_pal


class PaletteRefinerLoss(CraftFlatCoherentLoss):
    """
    Stage 8 / 8.1 structural_v5 loss for Pass-2 palette refinement.

    Builds directly on CraftFlatCoherentLoss (structural_v4) with stronger palette-compactness
    and flat-interior coherence weighting plus sharpened low-contrast 1px authorial detail
    protection (`contrast_ref = 0.06`, `detail_salience_boost = 3.5`) so palette-pointer outputs
    snap cleanly to the artwork's palette without erasing subtle 1px details, while preserving
    L(T, T) == 0, grad L(T, T) == 0, and the exact {"pixel", "pair", "pal", "mse"} telemetry schema.
    """

    def __init__(
        self,
        *,
        rgb_mse_weight: float = 0.75,
        oklab_charb_weight: float = 0.10,
        pair_weight: float = 0.15,
        palette_weight: float = 0.12,
        flat_coherence_weight: float = 0.10,
        flat_eps: float = 2e-4,
        detail_salience_boost: float = 3.5,
        isolation_contrast_ref: float = 0.06,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(
            rgb_mse_weight=rgb_mse_weight,
            oklab_charb_weight=oklab_charb_weight,
            pair_weight=pair_weight,
            palette_weight=palette_weight,
            flat_coherence_weight=flat_coherence_weight,
            flat_eps=flat_eps,
            detail_salience_boost=detail_salience_boost,
            eps=eps,
        )
        self.isolation_contrast_ref = float(isolation_contrast_ref)

    def _isolation_map(self, t_ok: torch.Tensor) -> torch.Tensor:
        return true_single_pixel_isolation_map(t_ok, contrast_ref=self.isolation_contrast_ref)


def thin_stroke_salience_map(
    tgt_ok_bhwc: torch.Tensor, contrast_ref: float = 0.08
) -> torch.Tensor:
    """Detect 1px thin strokes & manual AA pixels differing from opposite vertical or horizontal pairs.

    Returns a soft mask in [0, 1] that peaks on 1px lines, diagonals, and manual AA transitions
    where `(diff_u > 0 & diff_d > 0) | (diff_l > 0 & diff_r > 0)`, while remaining 0 inside
    multi-pixel flat interiors.
    """
    b, h, w, _ = tgt_ok_bhwc.shape
    if h <= 2 and w <= 2:
        return torch.zeros((b, h, w), device=tgt_ok_bhwc.device, dtype=tgt_ok_bhwc.dtype)
    x = tgt_ok_bhwc.detach().permute(0, 3, 1, 2)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    diff_u = (padded[:, :, :-2, 1:-1] - x).square().sum(dim=1).clamp(min=0.0).sqrt()
    diff_d = (padded[:, :, 2:, 1:-1] - x).square().sum(dim=1).clamp(min=0.0).sqrt()
    diff_l = (padded[:, :, 1:-1, :-2] - x).square().sum(dim=1).clamp(min=0.0).sqrt()
    diff_r = (padded[:, :, 1:-1, 2:] - x).square().sum(dim=1).clamp(min=0.0).sqrt()
    vert_thin = torch.minimum(diff_u, diff_d)
    horiz_thin = torch.minimum(diff_l, diff_r)
    thin_contrast = torch.maximum(vert_thin, horiz_thin)
    return (thin_contrast / contrast_ref).clamp(0.0, 1.0).square()


class UnifiedContourArtLoss(PaletteRefinerLoss):
    """Stage 8.3 structural_v6 loss for joint UnifiedPaletteCNN training on mixed art corpora.

    Builds on PaletteRefinerLoss (structural_v5) with:
    - 4.5x Oklab/RGB salience boost on 1px thin strokes & manual AA (`thin_stroke_boost = 3.5`).
    - Relaxed palette-pull gating on thin strokes & dithering (`1 - max(iso, 0.75 * thin)`).
    - Cross-contour chromatic bleed penalty on 4-neighbor contour boundaries (`t_a != t_b`)
      penalizing directional drift of `pred_a` toward `t_b` (and `pred_b` toward `t_a`).

    Satisfies L(T, T) == 0 and grad L(T, T) == 0 identically, while keeping the exact
    `{"pixel", "pair", "pal", "mse"}` telemetry schema.
    """

    def __init__(
        self,
        *,
        rgb_mse_weight: float = 0.75,
        oklab_charb_weight: float = 0.12,
        pair_weight: float = 0.15,
        palette_weight: float = 0.12,
        flat_coherence_weight: float = 0.10,
        bleed_weight: float = 0.12,
        flat_eps: float = 2e-4,
        detail_salience_boost: float = 3.5,
        thin_stroke_boost: float = 3.5,
        isolation_contrast_ref: float = 0.06,
        thin_contrast_ref: float = 0.08,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(
            rgb_mse_weight=rgb_mse_weight,
            oklab_charb_weight=oklab_charb_weight,
            pair_weight=pair_weight,
            palette_weight=palette_weight,
            flat_coherence_weight=flat_coherence_weight,
            flat_eps=flat_eps,
            detail_salience_boost=detail_salience_boost,
            isolation_contrast_ref=isolation_contrast_ref,
            eps=eps,
        )
        self.bleed_weight = float(bleed_weight)
        self.thin_stroke_boost = float(thin_stroke_boost)
        self.thin_contrast_ref = float(thin_contrast_ref)

    def _bleed_pair_term(
        self,
        p_ok_a: torch.Tensor,
        p_ok_b: torch.Tensor,
        t_ok_a: torch.Tensor,
        t_ok_b: torch.Tensor,
        t_rgb_a: torch.Tensor,
        t_rgb_b: torch.Tensor,
    ) -> torch.Tensor:
        if p_ok_a.numel() == 0:
            return p_ok_a.new_zeros(())
        edge_mask = (~(t_rgb_a == t_rgb_b).all(dim=-1)).to(dtype=p_ok_a.dtype)
        delta_t = t_ok_b - t_ok_a
        edge_len = (delta_t.square().sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        unit_ab = delta_t / edge_len
        # Positive projection means pred_a drifted across the contour toward neighbor t_b
        bleed_a = F.relu(((p_ok_a - t_ok_a) * unit_ab).sum(dim=-1))
        bleed_b = F.relu(((p_ok_b - t_ok_b) * (-unit_ab)).sum(dim=-1))
        bleed_a_smooth = (bleed_a.square() + self.eps * self.eps).sqrt() - self.eps
        bleed_b_smooth = (bleed_b.square() + self.eps * self.eps).sqrt() - self.eps
        return (edge_mask * 0.5 * (bleed_a_smooth + bleed_b_smooth)).mean()

    def forward_with_components(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float()
            target_f = target.detach().float()
            p_bhwc = pred_f.permute(0, 2, 3, 1)
            t_bhwc = target_f.permute(0, 2, 3, 1)
            p_ok = srgb_to_oklab(p_bhwc)
            t_ok = srgb_to_oklab(t_bhwc).detach()

            iso = self._isolation_map(t_ok)
            thin = thin_stroke_salience_map(t_ok, contrast_ref=self.thin_contrast_ref)
            salience = 1.0 + torch.maximum(
                self.detail_salience_boost * iso,
                self.thin_stroke_boost * thin,
            )

            l_pixel = self._pixel_term(p_bhwc, t_bhwc, p_ok, t_ok, salience)
            # Relax palette pull on thin strokes and manual AA
            relaxed_iso = torch.maximum(iso, 0.75 * thin)
            l_pair, l_pal = self._compute_pair_and_palette(p_bhwc, t_bhwc, p_ok, t_ok, relaxed_iso)

            _, h, w, _ = p_bhwc.shape
            bleed_terms: list[torch.Tensor] = []
            if w >= 2:
                bleed_terms.append(
                    self._bleed_pair_term(
                        p_ok[:, :, 1:],
                        p_ok[:, :, :-1],
                        t_ok[:, :, 1:],
                        t_ok[:, :, :-1],
                        t_bhwc[:, :, 1:],
                        t_bhwc[:, :, :-1],
                    )
                )
            if h >= 2:
                bleed_terms.append(
                    self._bleed_pair_term(
                        p_ok[:, 1:, :],
                        p_ok[:, :-1, :],
                        t_ok[:, 1:, :],
                        t_ok[:, :-1, :],
                        t_bhwc[:, 1:, :],
                        t_bhwc[:, :-1, :],
                    )
                )
            if bleed_terms and self.pair_weight > 0.0 and self.bleed_weight > 0.0:
                l_bleed = torch.stack(bleed_terms).mean()
                l_pair = l_pair + (self.bleed_weight / self.pair_weight) * l_bleed

            total = l_pixel + self.pair_weight * l_pair + self.palette_weight * l_pal
            raw_mse = F.mse_loss(pred_f.detach(), target_f).item()
            components = {
                "pixel": float(l_pixel.detach().item()),
                "pair": float(l_pair.detach().item()),
                "pal": float(l_pal.detach().item()),
                "mse": float(raw_mse),
            }
            return total, components
