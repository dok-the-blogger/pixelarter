"""Independent guards for Stage 9A supervision and inference telemetry."""

import numpy as np
import torch

from pixelarter.data.indexed import _sampled_gaps
from pixelarter.data.strokes import Stroke
from pixelarter.lab.cache import project_to_palette
from pixelarter.models.selective_refiner import SelectiveRefinerLoss, _project_to_palette_batch
from pixelarter.training.teacher_cache import _load_clean_work_full


def test_closed_gate_cannot_claim_a_repair_or_damage():
    # Both soft mixtures cross the boundary. A gate below 0.5 preserves F in Lab.
    base = torch.full((1, 3, 1, 2), 0.46)
    target = torch.zeros_like(base)
    target[..., 1] = 1
    proposal = torch.ones_like(base)
    palette = torch.tensor([[0.0] * 3, [1.0] * 3])
    for logit, expected in [(-0.5, 0.0), (0.0, 0.5)]:
        logits = torch.full((1, 1, 1, 2), logit, requires_grad=True)
        composed = base + logits.sigmoid() * (proposal - base)
        loss, stats = SelectiveRefinerLoss()(
            composed, logits, proposal, base, target, target_palette=palette
        )
        assert stats["helpful_edit_rate"] == stats["harmful_edit_rate"] == expected
        assert stats["pred_edit_rate"] == expected * 2
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 2


def test_batched_rgb8_and_margin_with_padding_and_chunk_boundary():
    torch.manual_seed(73)
    rgb = torch.rand(3, 3, 64, 64)
    pal = torch.randint(0, 256, (3, 96, 3)).float() / 255
    lengths = [1, 13, 96]
    for i, length in enumerate(lengths):
        pal[i, length:] = -1
    target = pal[:, 0, :, None, None].expand_as(rgb)
    proj, margin = _project_to_palette_batch(rgb, target, pal)
    for i, length in enumerate(lengths):
        colors = pal[i, :length]
        x = rgb[i].permute(1, 2, 0)
        expected = project_to_palette(
            (x * 255).round().byte().numpy(), (colors * 255).round().int().numpy()
        )
        assert np.array_equal(expected, (proj[i].permute(1, 2, 0) * 255).round().byte().numpy())
        if length == 1:
            assert torch.all(margin[i] == 1)
        else:
            ref = ((x[:, :, None] - colors[1:]) ** 2).sum(-1).amin(-1)
            torch.testing.assert_close(margin[i, 0], ref)


def test_teacher_palette_uses_only_visible_slots_in_slot_order(tmp_path):
    from pixelarter.formats.pixelart import PixelArtImage, save_pixelart

    img = PixelArtImage(
        width=4,
        height=2,
        palette_mode="embedded",
        palette_id=None,
        palette=["#000000", "#eeccbb", "#123456", "#010203"],
        indices=np.array([[3, 1, 0, 1], [1, 3, 0, 3]], dtype=np.uint8),
        transparent_index=0,
    )
    path = tmp_path / "palette.pixelart"
    save_pixelart(img, str(path))
    _, _, pal = _load_clean_work_full(path)
    assert (pal * 255).round().int().tolist() == [[238, 204, 187], [1, 2, 3]]


def test_gap_counts_exclude_context_and_partial_lines():
    spans = (
        Stroke(0, 2, 0, 1, 3, "interior"),
        Stroke(1, 1, 0, 1, 1, "interior"),
        Stroke(3, 5, 1, -1, 3, "boundary"),
        Stroke(4, 1, 0, 1, 5, "boundary"),
    )
    # Last anchor of the 5-pixel gap is outside the valid target.
    assert _sampled_gaps(spans, np.arange(1, 8), np.arange(1, 7)).tolist() == [1, 0, 1, 0, 0]
    assert _sampled_gaps(spans, np.arange(1, 8), np.arange(1, 8)).tolist() == [1, 0, 1, 0, 1]
