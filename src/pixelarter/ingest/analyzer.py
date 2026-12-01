import numpy as np

from pixelarter.palette.registry import get_builtin_palette


def analyze_alpha(img_rgba: np.ndarray) -> tuple[str, bool]:
    """
    Analyze the alpha channel.
    Returns:
        alpha_mode_summary: "none", "binary", "semi-transparent", "dirty"
        has_dirty_alpha: bool indicating if it has semi-transparent pixels
    """
    if img_rgba.shape[-1] != 4:
        return "none", False

    alpha = img_rgba[:, :, 3]
    unique_alphas = np.unique(alpha)

    if len(unique_alphas) == 1 and unique_alphas[0] == 255:
        return "none", False

    if all(a in (0, 255) for a in unique_alphas):
        return "binary", False

    semi_ratio = float(np.sum((alpha > 0) & (alpha < 255)) / alpha.size)
    if semi_ratio > 0.05:
        return "semi-transparent", True
    return "dirty", True


def analyze_colors(img_rgba: np.ndarray) -> tuple[int, int, float, float]:
    """
    Analyze colors.
    Returns:
        num_unique (int), num_rare (int), unique_ratio (float), rare_ratio (float)
    """
    pixels = img_rgba.reshape(-1, img_rgba.shape[-1])
    valid_pixels = pixels[pixels[:, 3] > 0] if img_rgba.shape[-1] == 4 else pixels

    if len(valid_pixels) == 0:
        return 0, 0, 0.0, 0.0

    valid_pixels = np.ascontiguousarray(valid_pixels)
    dtype = np.dtype((np.void, valid_pixels.dtype.itemsize * valid_pixels.shape[1]))
    unique_rows, counts = np.unique(valid_pixels.view(dtype), return_counts=True)

    num_unique = int(len(unique_rows))
    rare_threshold = max(3, len(valid_pixels) * 0.0005)
    num_rare = int(np.sum(counts < rare_threshold))

    unique_ratio = float(num_unique / len(valid_pixels))
    rare_ratio = float(num_rare / num_unique) if num_unique > 0 else 0.0

    return num_unique, num_rare, unique_ratio, rare_ratio


def detect_integer_scale(img_rgba: np.ndarray, max_scale: int = 16) -> tuple[int | None, bool]:
    """
    Detect if the image is an unshifted integer upscale (divisible by scale).
    Returns:
        scale (int or None): The detected scale factor (2 to max_scale).
        is_strict (bool): True if the upscale is strictly mechanical without deviations inside blocks.
    """
    h, w, c = img_rgba.shape

    for scale in range(max_scale, 1, -1):
        if h >= 2 * scale and w >= 2 * scale and h % scale == 0 and w % scale == 0:
            new_h, new_w = h // scale, w // scale

            blocks = img_rgba.reshape(new_h, scale, new_w, scale, c)
            blocks = blocks.transpose(0, 2, 1, 3, 4).reshape(new_h * new_w, scale * scale, c)

            diffs = blocks.max(axis=1) - blocks.min(axis=1)
            max_diff_overall = int(diffs.max())

            if max_diff_overall == 0:
                return scale, True
            if max_diff_overall < 10:
                return scale, False

    return None, False


def _grid_cells_are_uniform(
    img_rgba: np.ndarray, scale: int, ox: int, oy: int
) -> bool:
    h, w, _ = img_rgba.shape
    x_bounds = sorted({0, w, *range(ox, w, scale)})
    y_bounds = sorted({0, h, *range(oy, h, scale)})

    for yi in range(len(y_bounds) - 1):
        y0, y1 = y_bounds[yi], y_bounds[yi + 1]
        for xi in range(len(x_bounds) - 1):
            x0, x1 = x_bounds[xi], x_bounds[xi + 1]
            cell = img_rgba[y0:y1, x0:x1]
            if np.any(cell != cell[0, 0]):
                return False
    return True


def detect_shifted_grid(
    img_rgba: np.ndarray, max_scale: int = 16
) -> tuple[int | None, tuple[int, int] | None]:
    """
    Detect a strict integer pixel grid that is phase-shifted or has cropped edges
    (so width/height are not cleanly divisible by scale or transitions start at non-zero offset).
    """
    h, w, _ = img_rgba.shape
    if h < 4 or w < 4:
        return None, None

    x_trans = np.nonzero(np.any(img_rgba[:, 1:] != img_rgba[:, :-1], axis=(0, 2)))[0] + 1
    y_trans = np.nonzero(np.any(img_rgba[1:, :] != img_rgba[:-1, :], axis=(1, 2)))[0] + 1

    if len(x_trans) == 0 or len(y_trans) == 0 or (len(x_trans) < 2 and len(y_trans) < 2):
        return None, None

    for scale in range(max_scale, 1, -1):
        if h < scale or w < scale:
            continue

        x_mods = np.unique(x_trans % scale)
        y_mods = np.unique(y_trans % scale)
        if len(x_mods) != 1 or len(y_mods) != 1:
            continue

        ox, oy = int(x_mods[0]), int(y_mods[0])
        if ox == 0 and oy == 0 and h % scale == 0 and w % scale == 0:
            continue

        if _grid_cells_are_uniform(img_rgba, scale, ox, oy):
            return scale, (ox, oy)

    return None, None


def _has_crisp_subgrid_block(
    img_rgba: np.ndarray, scale: int, ox: int, oy: int
) -> bool:
    h, w, c = img_rgba.shape
    y_end = oy + ((h - oy) // scale) * scale
    x_end = ox + ((w - ox) // scale) * scale
    if y_end <= oy or x_end <= ox:
        return False

    cropped = img_rgba[oy:y_end, ox:x_end]
    ny = (y_end - oy) // scale
    nx = (x_end - ox) // scale
    blocks = cropped.reshape(ny, scale, nx, scale, c)
    blocks = blocks.transpose(0, 2, 1, 3, 4).reshape(ny * nx, scale * scale, c)
    block_diffs = (blocks.max(axis=1).astype(int) - blocks.min(axis=1).astype(int)).max(axis=1)
    return bool(np.any(block_diffs >= 10))


def _check_mixel_scale(
    img_rgba: np.ndarray,
    scale: int,
    col_weights: np.ndarray,
    row_weights: np.ndarray,
    x_positions: np.ndarray,
    y_positions: np.ndarray,
) -> float | None:
    total_x = int(col_weights.sum())
    total_y = int(row_weights.sum())

    x_phase_sums = [int(col_weights[x_positions % scale == p].sum()) for p in range(scale)]
    y_phase_sums = [int(row_weights[y_positions % scale == p].sum()) for p in range(scale)]

    ox = int(np.argmax(x_phase_sums))
    oy = int(np.argmax(y_phase_sums))
    aligned_x = x_phase_sums[ox]
    aligned_y = y_phase_sums[oy]

    # Require at least 2 real coarse grid lines (each spanning >= scale pixels) on both axes
    active_x_lines = int(np.sum(col_weights[x_positions % scale == ox] >= scale))
    active_y_lines = int(np.sum(row_weights[y_positions % scale == oy] >= scale))
    if active_x_lines < 2 or active_y_lines < 2:
        return None
    if aligned_x / total_x < 0.75 or aligned_y / total_y < 0.75:
        return None

    off_grid_transitions = (total_x - aligned_x) + (total_y - aligned_y)
    off_grid_ratio = float(off_grid_transitions / (total_x + total_y))
    if off_grid_ratio <= 0.0 or off_grid_ratio > 0.25:
        return None

    if _has_crisp_subgrid_block(img_rgba, scale, ox, oy):
        return off_grid_ratio
    return None


def detect_mixels(
    img_rgba: np.ndarray, max_scale: int = 16
) -> tuple[bool, int | None, float]:
    """
    Detect mixed pixel sizes (mixels): a dominant coarse pixel grid (scale >= 2)
    violated by a minority of finer off-grid pixel transitions with crisp contrast.
    """
    h, w, _ = img_rgba.shape
    if h < 8 or w < 8:
        return False, None, 0.0

    col_weights = np.any(img_rgba[:, 1:] != img_rgba[:, :-1], axis=-1).sum(axis=0)
    row_weights = np.any(img_rgba[1:, :] != img_rgba[:-1, :], axis=-1).sum(axis=1)
    if int(col_weights.sum()) == 0 or int(row_weights.sum()) == 0:
        return False, None, 0.0

    x_positions = np.arange(1, w)
    y_positions = np.arange(1, h)

    for scale in range(max_scale, 1, -1):
        if h < 3 * scale or w < 3 * scale:
            continue
        off_grid_ratio = _check_mixel_scale(
            img_rgba, scale, col_weights, row_weights, x_positions, y_positions
        )
        if off_grid_ratio is not None:
            return True, scale, off_grid_ratio

    return False, None, 0.0


def _check_aa_axis(a_rgb, mid_rgb, b_rgb, a_op, mid_op, b_op) -> np.ndarray:
    valid = a_op & mid_op & b_op
    diff_ab = b_rgb - a_rgb
    dist_ab_sq = np.sum(diff_ab * diff_ab, axis=-1)
    valid &= dist_ab_sq >= 900.0
    valid &= np.any(mid_rgb != a_rgb, axis=-1) & np.any(mid_rgb != b_rgb, axis=-1)

    if not np.any(valid):
        return np.zeros(valid.shape, dtype=bool)

    safe_denom = np.where(valid, dist_ab_sq, 1.0)
    t = np.sum((mid_rgb - a_rgb) * diff_ab, axis=-1) / safe_denom
    proj = a_rgb + t[..., None] * diff_ab
    perp_sq = np.sum((mid_rgb - proj) ** 2, axis=-1)

    return valid & (t >= 0.05) & (t <= 0.95) & (perp_sq <= 144.0)


def analyze_rgb_antialiasing(img_rgba: np.ndarray) -> tuple[bool, int, float]:
    """
    Detect opaque-background RGB anti-aliasing / soft edge interpolation / bilinear blur.
    """
    h, w, c = img_rgba.shape
    if h < 3 or w < 3:
        return False, 0, 0.0

    rgb = img_rgba[:, :, :3].astype(np.float32)
    opaque = (img_rgba[:, :, 3] == 255) if c == 4 else np.ones((h, w), dtype=bool)

    aa_mask = np.zeros((h, w), dtype=bool)
    aa_mask[:, 1:-1] |= _check_aa_axis(
        rgb[:, :-2], rgb[:, 1:-1], rgb[:, 2:],
        opaque[:, :-2], opaque[:, 1:-1], opaque[:, 2:],
    )
    aa_mask[1:-1, :] |= _check_aa_axis(
        rgb[:-2, :], rgb[1:-1, :], rgb[2:, :],
        opaque[:-2, :], opaque[1:-1, :], opaque[2:, :],
    )

    edge_mask = np.zeros((h, w), dtype=bool)
    h_edge = np.any(img_rgba[:, 1:] != img_rgba[:, :-1], axis=-1)
    v_edge = np.any(img_rgba[1:, :] != img_rgba[:-1, :], axis=-1)
    edge_mask[:, :-1] |= h_edge
    edge_mask[:, 1:] |= h_edge
    edge_mask[:-1, :] |= v_edge
    edge_mask[1:, :] |= v_edge
    edge_mask &= opaque

    aa_pixel_count = int(np.sum(aa_mask))
    edge_pixel_count = int(np.sum(edge_mask))
    aa_edge_ratio = float(aa_pixel_count / edge_pixel_count) if edge_pixel_count > 0 else 0.0

    has_rgb_aa = (aa_pixel_count >= 4 and aa_edge_ratio >= 0.04) or (
        aa_pixel_count >= 2 and aa_edge_ratio >= 0.15
    )
    return has_rgb_aa, aa_pixel_count, aa_edge_ratio


def analyze_orphans(img_rgba: np.ndarray) -> tuple[int, int, float]:
    """
    Detect isolated 1x1 pixels (orphans) whose exact RGBA differs from all 8 neighbors.
    Also counts single-occurrence noise orphans (orphan pixels whose color appears only once).
    """
    h, w, c = img_rgba.shape
    if h < 3 or w < 3:
        return 0, 0, 0.0

    opaque = (img_rgba[:, :, 3] > 0) if c == 4 else np.ones((h, w), dtype=bool)
    total_opaque = int(np.sum(opaque))
    if total_opaque == 0:
        return 0, 0, 0.0

    padded = np.pad(
        img_rgba.astype(np.int16),
        ((1, 1), (1, 1), (0, 0)),
        mode="constant",
        constant_values=-1,
    )
    center = padded[1:-1, 1:-1]

    has_same_neighbor = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            has_same_neighbor |= np.all(center == neighbor, axis=-1)

    orphan_mask = opaque & (~has_same_neighbor)
    orphan_count = int(np.sum(orphan_mask))
    if orphan_count == 0:
        return 0, 0, 0.0

    flat_opaque = np.ascontiguousarray(img_rgba[opaque])
    dtype = np.dtype((np.void, flat_opaque.dtype.itemsize * c))
    unique_rows, counts = np.unique(flat_opaque.view(dtype), return_counts=True)
    singleton_bytes = unique_rows[counts == 1].tobytes()
    singleton_set = {
        singleton_bytes[i : i + c] for i in range(0, len(singleton_bytes), c)
    }

    orphan_pixels = np.ascontiguousarray(img_rgba[orphan_mask])
    noise_orphan_count = sum(1 for row in orphan_pixels if row.tobytes() in singleton_set)

    return orphan_count, int(noise_orphan_count), float(orphan_count / total_opaque)


def analyze_doubles(img_rgba: np.ndarray) -> int:
    """
    Advisory structural metric: count 2x2 L-shaped 'double' corner patterns on thin outlines.
    """
    h, w, c = img_rgba.shape
    if h < 2 or w < 2:
        return 0

    if c == 4:
        packed = np.ascontiguousarray(img_rgba).view(np.uint32).reshape(h, w)
    else:
        rgba = np.dstack([img_rgba, np.full((h, w), 255, dtype=np.uint8)])
        packed = np.ascontiguousarray(rgba).view(np.uint32).reshape(h, w)

    unique_vals, counts = np.unique(packed, return_counts=True)
    outline_colors = unique_vals[counts <= max(4, int(h * w * 0.15))]
    if len(outline_colors) == 0:
        return 0

    tl, tr = packed[:-1, :-1], packed[:-1, 1:]
    bl, br = packed[1:, :-1], packed[1:, 1:]

    is_outline = np.isin(packed, outline_colors)
    c1 = is_outline[:-1, :-1] & (tl == tr) & (tl == bl) & (tl != br)
    c2 = is_outline[:-1, 1:] & (tr == tl) & (tr == br) & (tr != bl)
    c3 = is_outline[1:, :-1] & (bl == tl) & (bl == br) & (bl != tr)
    c4 = is_outline[1:, 1:] & (br == tr) & (br == bl) & (br != tl)

    return int(np.sum(c1 | c2 | c3 | c4))


def analyze_palette_compliance(
    img_rgba: np.ndarray, palette_id: str
) -> tuple[bool, int, float]:
    """
    Check whether every non-transparent pixel strictly matches a color in the given builtin palette.
    """
    hex_colors = get_builtin_palette(palette_id)
    allowed_rgb = {
        (int(h.lstrip("#")[0:2], 16), int(h.lstrip("#")[2:4], 16), int(h.lstrip("#")[4:6], 16))
        for h in hex_colors
    }

    pixels = img_rgba.reshape(-1, img_rgba.shape[-1])
    valid = pixels[pixels[:, 3] > 0][:, :3] if img_rgba.shape[-1] == 4 else pixels[:, :3]
    if len(valid) == 0:
        return True, 0, 0.0

    valid_contig = np.ascontiguousarray(valid)
    dtype = np.dtype((np.void, valid_contig.dtype.itemsize * 3))
    unique_rows, counts = np.unique(valid_contig.view(dtype), return_counts=True)
    unique_rgb = np.frombuffer(unique_rows.tobytes(), dtype=valid.dtype).reshape(-1, 3)

    off_unique = 0
    off_pixels = 0
    for rgb_val, cnt in zip(unique_rgb, counts, strict=True):
        if (int(rgb_val[0]), int(rgb_val[1]), int(rgb_val[2])) not in allowed_rgb:
            off_unique += 1
            off_pixels += int(cnt)

    return (off_unique == 0), off_unique, float(off_pixels / len(valid))


def analyze_discreteness(img_rgba: np.ndarray) -> float:
    """
    Heuristics to check how discrete/pixel-art-like the image is.
    Check flat regions. Returns flat_ratio.
    """
    if img_rgba.shape[0] < 2 or img_rgba.shape[1] < 2:
        return 1.0

    diff_h = np.sum(np.abs(img_rgba[:, 1:].astype(int) - img_rgba[:, :-1].astype(int)), axis=-1)
    diff_v = np.sum(np.abs(img_rgba[1:, :].astype(int) - img_rgba[:-1, :].astype(int)), axis=-1)

    flat_ratio_h = np.sum(diff_h == 0) / diff_h.size
    flat_ratio_v = np.sum(diff_v == 0) / diff_v.size
    return float((flat_ratio_h + flat_ratio_v) / 2)
