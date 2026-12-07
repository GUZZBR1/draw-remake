"""Deterministic counterfactual strips for the future PaperEdgeNet.

The input is a native-resolution RGB strip perpendicular to a candidate paper edge.  x is the
normal direction (outside -> inside) and y is tangent to the candidate line.  The generator's job
is not to look realistic in isolation; it is to create nearly identical local gradients whose
correct physical interpretation changes with context.
"""
import math

import numpy as np

WIDTH = 32          # normal samples, outside -> inside
HEIGHT = 32         # tangent samples
CENTER = WIDTH // 2
OFFSETS = tuple(range(-6, 7))

FAMILIES = (
    'physical_plain',
    'physical_light_desk',
    'physical_colored_desk',
    'physical_bright_beyond_dark',
    'print_thin_rule',
    'print_thick_rule',
    'print_saturated',
    'internal_low_chroma_shadow',
    'ambiguous_near_bright_surface',
    'ambiguous_thick_print',
)


def _color(rng, low_chroma=True, bright=False, saturated=False):
    if saturated:
        # Exact hue accuracy does not matter here; saturation does.
        c1 = rng.uniform(160 if bright else 70, 245)
        c2 = rng.uniform(20, 100)
        order = rng.permutation(3)
        out = np.zeros(3)
        out[order[0]] = c1
        out[order[1]] = c1 * rng.uniform(0.65, 0.95)
        out[order[2]] = c2
        return np.clip(out, 0, 255)
    base = rng.uniform(175 if bright else 35, 245 if bright else 210)
    spread = rng.uniform(2, 18 if low_chroma else 70)
    return np.clip(base + rng.uniform(-spread, spread, 3), 0, 255)


def _surface_noise(image, rng, amount=None):
    amount = rng.uniform(1.0, 5.0) if amount is None else amount
    noise = rng.normal(0, amount, image.shape[:2])[..., None]
    # A faint tangent-consistent texture keeps the network from keying on perfectly flat fills.
    wave = rng.uniform(-2.0, 2.0, (image.shape[0], 1))
    return np.clip(image + noise + wave[..., None], 0, 255)


def _soften(image, rng):
    sigma = rng.uniform(0.0, 1.1)
    if sigma <= 0.05:
        return image
    radius = max(1, int(math.ceil(sigma * 2)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x * x) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    out = np.pad(image, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    # separable horizontal blur, enough for edge anti-aliasing in a synthetic strip
    blurred = np.zeros_like(image, dtype=np.float32)
    for tap, weight in enumerate(kernel):
        blurred += weight * out[:, tap:tap + image.shape[1], :]
    return blurred


def _finish(image, rng, gain=None):
    image = image.astype(np.float32)
    if gain is None:
        gain = math.exp(rng.uniform(math.log(0.45), math.log(1.25)))
    image = image * gain
    image += rng.normal(0, rng.uniform(0.2, 2.2), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def make_strip(rng, family):
    """Return (image, edge, valid, offset, counterfactual_id).

    edge=1 means the central candidate is a physical paper/background boundary.  valid=0 marks an
    intentionally ambiguous case: the model is trained to withhold certainty rather than separate
    evidence that is not present.
    """
    if family not in FAMILIES:
        raise ValueError(f'unknown paper-edge family {family!r}')
    offset = int(rng.choice(OFFSETS))
    boundary = CENTER + offset
    paper = _color(rng, low_chroma=True, bright=True)
    dark_desk = _color(rng, low_chroma=False, bright=False)
    light_desk = _color(rng, low_chroma=True, bright=True) * rng.uniform(0.78, 0.9)
    colored_desk = _color(rng, saturated=True, bright=True)
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    edge = 0.0
    valid = 1.0

    physical = family.startswith('physical_') or family == 'ambiguous_near_bright_surface'
    desk = dark_desk
    if family == 'physical_light_desk':
        desk = light_desk
    elif family == 'physical_colored_desk':
        desk = colored_desk

    if physical:
        image[:] = desk
        image[:, boundary:, :] = paper
        if family in ('physical_bright_beyond_dark', 'ambiguous_near_bright_surface'):
            gap = int(rng.integers(2, 5) if family == 'ambiguous_near_bright_surface' else int(rng.integers(5, 9)))
            bright = paper * rng.uniform(0.82, 0.96)
            image[:, :max(0, boundary - gap), :] = bright
            # If the bright surface starts almost at the boundary, the strip cannot prove whether
            # it is a separate object or a return to paper.  Keep the physical truth but mark the
            # evidence invalid instead of forcing a confident answer.
            valid = 0.0 if family == 'ambiguous_near_bright_surface' else 1.0
        edge = 1.0
    else:
        image[:] = paper
        thickness = {
            'print_thin_rule': int(rng.integers(2, 5)),
            'print_thick_rule': int(rng.integers(7, 12)),
            'print_saturated': int(rng.integers(2, 6)),
            'internal_low_chroma_shadow': int(rng.integers(7, 12)),
            'ambiguous_thick_print': int(rng.integers(10, 16)),
        }[family]
        if family == 'print_saturated':
            ink = _color(rng, saturated=True, bright=True)
        elif family == 'internal_low_chroma_shadow':
            ink = paper * rng.uniform(0.72, 0.86)
        else:
            ink = _color(rng, low_chroma=False, bright=False) * rng.uniform(0.05, 0.45)
        # The false physical candidate is the ink-to-paper transition on the rule's inner side:
        # ink lies outside the candidate and paper lies inside it, just like a desk-to-paper edge.
        # Leave paper farther outside too, so the model can learn that the intervening dark band is
        # bounded print rather than an actual sheet boundary.
        ink_start = max(0, boundary - thickness)
        image[:, ink_start:boundary, :] = ink
        if boundary - thickness <= 2 or family == 'ambiguous_thick_print':
            # Without a visible paper return on the outside, a thick rule and a physical edge can be
            # the same strip. That is evidence-insufficient, not a negative to separate confidently.
            valid = 0.0

    image = _surface_noise(image, rng)
    image = _soften(image, rng)
    image = _finish(image, rng)
    return image, edge, valid, offset


def sample(seed, family=None):
    rng = np.random.default_rng(seed)
    if family is None:
        family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    image, edge, valid, offset = make_strip(rng, family)
    return {
        'image': image,
        'edge': np.float32(edge),
        'valid': np.float32(valid),
        'offset_index': np.int64(OFFSETS.index(offset)),
        'offset': offset,
        'family': family,
    }


def split_families(holdout=()):
    holdout = set(holdout)
    unknown = holdout - set(FAMILIES)
    if unknown:
        raise ValueError(f'unknown holdout families: {sorted(unknown)}')
    train = [family for family in FAMILIES if family not in holdout]
    test = [family for family in FAMILIES if family in holdout]
    if not train or (holdout and not test):
        raise ValueError('family split must leave both train and holdout families')
    return train, test


def encode_batch(records):
    return (np.stack([r['image'].transpose(2, 0, 1) for r in records]).astype(np.float32) / 255.0,
            np.array([r['offset_index'] for r in records], dtype=np.int64),
            np.array([r['edge'] for r in records], dtype=np.float32),
            np.array([r['valid'] for r in records], dtype=np.float32))
