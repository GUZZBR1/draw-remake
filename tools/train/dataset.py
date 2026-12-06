"""Training samples for the writing-tip heatmap model.

Two sources: heavily augmented crops around annotated real tips, and synthetic writing
instruments (random color, thickness, transparency, angle, partial occluders) drawn over
real backgrounds. The model is never told what kind of instrument it is looking at.
"""
import hashlib
import json
import math

import cv2
import numpy as np

SCALE = 0.5          # model works on half-resolution frames
CROP = 128           # training crop, model pixels
STRIDE = 4
SPLITS = {'train': [(0, 465), (670, 760)], 'val': [(466, 590)], 'test': [(900, 1055)]}
NEGATIVE_RANGES = [(105, 135)]  # no instrument over the sheet


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_annotations(path, video_path):
    records = []
    expected_video_sha256 = None
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get('type') == 'meta' and record.get('video_sha256'):
                expected_video_sha256 = record['video_sha256']
            elif record.get('type') == 'frame':
                records.append(record)
    if expected_video_sha256 is None:
        raise ValueError(f'{path} does not record video_sha256')
    actual_sha256 = sha256_file(video_path)
    if actual_sha256 != expected_video_sha256:
        raise ValueError(
            f'video_sha256 mismatch for {video_path}: expected {expected_video_sha256}, got {actual_sha256}'
        )
    return records


def in_ranges(sequence, ranges):
    return any(a <= sequence <= b for a, b in ranges)


def load_frames(video, wanted):
    capture = cv2.VideoCapture(video)
    frames, index = {}, 0
    while True:
        ok, image = capture.read()
        if not ok:
            return frames
        if index in wanted:
            frames[index] = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        index += 1


def warp(image, center, target, angle, scale, flip):
    """Crop where source point `center` lands on `target` after rotation/scale/flip."""
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = np.array([[c * flip, -s, 0.0], [s * flip, c, 0.0]])
    matrix[:, 2] = np.asarray(target) - matrix[:, :2] @ np.asarray(center)
    return cv2.warpAffine(image, matrix, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def draw_instrument(image, tip, rng):
    layer = image.copy()
    angle = rng.uniform(0, 2 * math.pi)
    axis = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-axis[1], axis[0]])
    half = rng.uniform(3.0, 9.0)
    cone = rng.uniform(8.0, 24.0)
    length = rng.uniform(60.0, 220.0)
    body = rng.integers(0, 256, 3).tolist()
    point = [int(v) for v in rng.integers(20, 200, 3)]
    wood = [int(v) for v in np.clip(np.array([110, 170, 210]) + rng.integers(-60, 40, 3), 0, 255)]
    tip = np.asarray(tip, float)
    base = tip + axis * cone
    end = tip + axis * length

    def poly(points, color):
        cv2.fillConvexPoly(layer, np.round(np.array(points) * 16).astype(np.int32), color, cv2.LINE_AA, 4)

    poly([base + side * half, end + side * half, end - side * half, base - side * half], body)
    poly([tip, base + side * half, base - side * half], wood if rng.random() < 0.5 else point)
    poly([tip, tip + axis * cone * 0.3 + side * half * 0.3, tip + axis * cone * 0.3 - side * half * 0.3], point)
    if rng.random() < 0.5:  # highlight stripe
        poly([base, end, end + side * half * 0.4, base + side * half * 0.4], [230, 230, 230])
    alpha = rng.uniform(0.55, 1.0)
    if rng.random() < 0.5:  # cast shadow, offset from the instrument
        shift = rng.uniform(-14, 14, 2)
        shadow = np.zeros(image.shape[:2], np.float32)
        cv2.line(shadow, tuple(map(int, base + shift)), tuple(map(int, end + shift)), 1.0, int(half * 2))
        shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)[..., None]
        image = (image * (1.0 - 0.3 * shadow)).astype(np.uint8)
        layer = (layer * (1.0 - 0.3 * shadow)).astype(np.uint8)
    out = cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0.0)
    for _ in range(rng.integers(0, 3)):  # fingers gripping the body, never over the tip
        where = tip + axis * rng.uniform(cone + 14, cone + 50) + side * rng.uniform(-10, 10)
        skin = [int(v) for v in np.clip(np.array([135, 150, 195]) + rng.integers(-40, 30, 3), 0, 255)]
        cv2.ellipse(out, tuple(map(int, where)), (int(rng.uniform(10, 28)), int(rng.uniform(7, 14))),
                    rng.uniform(0, 180), 0, 360, skin, -1, cv2.LINE_AA)
    return out


def photometric(image, rng):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.5)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    image = image * rng.uniform(0.7, 1.25) + rng.uniform(-25, 25)
    if rng.random() < 0.4:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.2:
        size = int(rng.integers(3, 8))
        kernel = np.zeros((size, size), np.float32)
        kernel[size // 2] = 1.0 / size
        rotation = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rotation, (size, size))
        image = cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))
    image += rng.normal(0, rng.uniform(0, 6), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


class Sampler:
    def __init__(self, frames, annotations):
        train = [r for r in annotations if in_ranges(r['sequence'], SPLITS['train'])]
        self.positives = [(frames[r['sequence']], np.array(r['tip_image']) * SCALE, r.get('contact'))
                          for r in train if r.get('visibility') == 'visible']
        self.negatives = [frames[i] for i in sorted(frames) if in_ranges(i, NEGATIVE_RANGES)]
        if not self.positives or not self.negatives:
            raise ValueError('faltam amostras de treino')

    def _background(self, rng):
        """Random crop from a training frame that does not contain its annotated tip."""
        if rng.random() < 0.5:
            image, tip = self.negatives[rng.integers(len(self.negatives))], None
        else:
            image, tip, _ = self.positives[rng.integers(len(self.positives))]
        while True:
            center = np.array([rng.uniform(260, 700), rng.uniform(70, 420)])
            if tip is None or np.linalg.norm(center - tip) > 140:
                break
        return warp(image, center, (CROP / 2, CROP / 2), rng.uniform(-math.pi, math.pi), rng.uniform(0.75, 1.3),
                    rng.choice([-1, 1]))

    def sample(self, rng):
        kind = rng.random()
        target = rng.uniform(16, CROP - 16, 2)
        tip, contact = None, None
        if kind < 0.40:
            image, center, raw_contact = self.positives[rng.integers(len(self.positives))]
            image = warp(image, center, target, rng.uniform(-math.pi, math.pi), rng.uniform(0.7, 1.4),
                         rng.choice([-1, 1]))
            tip = target
            if raw_contact == 'touch':
                contact = 1.0
            elif raw_contact == 'hover':
                contact = 0.0
        elif kind < 0.75:
            image, tip = draw_instrument(self._background(rng), target, rng), target
        else:
            image = self._background(rng)
        return photometric(image, rng), tip, contact


def encode(tip, contact=None):
    size = CROP // STRIDE
    heat = np.zeros((1, size, size), np.float32)
    offset = np.zeros((2, size, size), np.float32)
    mask = np.zeros((1, size, size), np.float32)
    contact_target = np.zeros((1, size, size), np.float32)
    contact_mask = np.zeros((1, size, size), np.float32)
    if tip is not None:
        position = np.asarray(tip) / STRIDE
        cell = np.clip(position.astype(int), 0, size - 1)
        yy, xx = np.mgrid[0:size, 0:size]
        heat[0] = np.exp(-((xx - cell[0]) ** 2 + (yy - cell[1]) ** 2) / (2 * 1.0 ** 2))
        offset[:, cell[1], cell[0]] = position - cell
        mask[0, cell[1], cell[0]] = 1
        if contact is not None:
            contact_target[0, cell[1], cell[0]] = float(contact)
            contact_mask[0, cell[1], cell[0]] = 1
    return heat, offset, mask, contact_target, contact_mask
