"""MolScribe's own albumentations transforms (albumentations >= 2.0).

albumentations 2.x removed the functional helpers this module used (safe_rotate_enlarged_img_size, keypoint_rotate,
pad_with_params, grid_distortion, geometric.functional.resize) and changed the transform API:
`update_params` -> `get_params_dependent_on_data`, `apply_to_keypoint` (one tuple) -> `apply_to_keypoints`
(an (N, 4+) array: x, y, angle, scale), no `always_apply`. The helpers are ported here from albumentations 1.1.0
(MIT, Copyright (c) 2017 Buslaev Alexander, Parinov Alexander, Khvedchenya Eugene, Iglovikov Vladimir, Druzhinin
Mikhail) with the same math, so the output of the inference transforms does not change.
"""
import math
import random

import albumentations as A
import cv2
import numpy as np


def pad_with_params(img, h_pad_top, h_pad_bottom, w_pad_left, w_pad_right, border_mode=cv2.BORDER_REFLECT_101,
                    value=None):
    return cv2.copyMakeBorder(img, h_pad_top, h_pad_bottom, w_pad_left, w_pad_right, border_mode, value=value)


def safe_rotate_enlarged_img_size(angle: float, rows: int, cols: int):
    deg_angle = abs(angle)
    # The rotation angle
    angle = np.deg2rad(deg_angle % 90)
    # The width of the frame to contain the rotated image
    r_cols = cols * np.cos(angle) + rows * np.sin(angle)
    # The height of the frame to contain the rotated image
    r_rows = cols * np.sin(angle) + rows * np.cos(angle)
    # The above calculations work as is for 0<90 degrees, and for 90<180 the cols and rows are flipped
    if deg_angle > 90:
        return int(r_cols), int(r_rows)
    else:
        return int(r_rows), int(r_cols)


def safe_rotate(
    img: np.ndarray,
    angle: int = 0,
    interpolation: int = cv2.INTER_LINEAR,
    value: int = None,
    border_mode: int = cv2.BORDER_REFLECT_101,
):
    old_rows, old_cols = img.shape[:2]

    # getRotationMatrix2D needs coordinates in reverse order (width, height) compared to shape
    image_center = (old_cols / 2, old_rows / 2)

    # Rows and columns of the rotated image (not cropped)
    new_rows, new_cols = safe_rotate_enlarged_img_size(angle=angle, rows=old_rows, cols=old_cols)

    # Rotation Matrix
    rotation_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)

    # Shift the image to create padding
    rotation_mat[0, 2] += new_cols / 2 - image_center[0]
    rotation_mat[1, 2] += new_rows / 2 - image_center[1]

    # rotate image with the new bounds (images here have <= 4 channels: no chunking needed)
    return cv2.warpAffine(img, M=rotation_mat, dsize=(new_cols, new_rows), flags=interpolation,
                          borderMode=border_mode, borderValue=value)


def keypoints_safe_rotate(keypoints: np.ndarray, angle, rows, cols):
    """Vectorised port of keypoint_safe_rotate + albumentations 1.1.0 keypoint_rotate."""
    if not len(keypoints):  # inference passes keypoints=[]
        return keypoints
    keypoints = keypoints.copy()
    new_rows, new_cols = safe_rotate_enlarged_img_size(angle=angle, rows=rows, cols=cols)
    col_diff = (new_cols - cols) / 2
    row_diff = (new_rows - rows) / 2
    # Shift keypoint (the int() truncation of 1.1.0 is kept)
    xy = np.stack([(keypoints[:, 0] + col_diff).astype(int), (keypoints[:, 1] + row_diff).astype(int)], axis=1)
    # Rotate keypoint
    matrix = cv2.getRotationMatrix2D(((new_cols - 1) * 0.5, (new_rows - 1) * 0.5), angle, 1.0)
    # 1.1.0 passed an int array to cv2.transform, so the result was rounded to whole pixels: kept as is
    xy = cv2.transform(xy.reshape(-1, 1, 2).astype(np.int32), matrix).reshape(-1, 2)
    keypoints[:, :2] = xy
    if keypoints.shape[1] > 2:  # angle, wrapped to [0, 2pi) like 1.1.0's angle_2pi_range
        keypoints[:, 2] = np.mod(keypoints[:, 2] + math.radians(angle), 2 * math.pi)
    return keypoints


class SafeRotate(A.DualTransform):
    """Rotate by a random angle in [-limit, limit] and ENLARGE the canvas so nothing is cut off
    (albumentations' own SafeRotate keeps the size and scales the image down)."""

    def __init__(
        self,
        limit=90,
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REFLECT_101,
        value=None,
        mask_value=None,
        p=0.5,
    ):
        super().__init__(p=p)
        self.limit = (-limit, limit) if np.isscalar(limit) else tuple(limit)
        self.interpolation = interpolation
        self.border_mode = border_mode
        self.value = value
        self.mask_value = mask_value

    def get_params(self):
        return {"angle": random.uniform(self.limit[0], self.limit[1])}

    def apply(self, img, angle=0, interpolation=cv2.INTER_LINEAR, **params):
        return safe_rotate(
            img=img, value=self.value, angle=angle, interpolation=interpolation, border_mode=self.border_mode)

    def apply_to_mask(self, mask, angle=0, **params):
        return safe_rotate(
            img=mask, value=self.mask_value, angle=angle, interpolation=cv2.INTER_NEAREST, border_mode=self.border_mode)

    def apply_to_keypoints(self, keypoints, angle=0, shape=None, **params):
        return keypoints_safe_rotate(keypoints, angle=angle, rows=shape[0], cols=shape[1])

    def get_transform_init_args_names(self):
        return ('limit', 'interpolation', 'border_mode', 'value', 'mask_value')


class CropWhite(A.DualTransform):

    def __init__(self, value=(255, 255, 255), pad=0, p=1.0):
        super(CropWhite, self).__init__(p=p)
        self.value = value
        self.pad = pad
        assert pad >= 0

    @property
    def targets_as_params(self):
        return ["image"]

    def get_params_dependent_on_data(self, params, data):
        img = data["image"]
        height, width, _ = img.shape
        x = (img != self.value).sum(axis=2)
        if x.sum() == 0:
            return {}
        row_sum = x.sum(axis=1)
        top = 0
        while row_sum[top] == 0 and top+1 < height:
            top += 1
        bottom = height
        while row_sum[bottom-1] == 0 and bottom-1 > top:
            bottom -= 1
        col_sum = x.sum(axis=0)
        left = 0
        while col_sum[left] == 0 and left+1 < width:
            left += 1
        right = width
        while col_sum[right-1] == 0 and right-1 > left:
            right -= 1
        return {"crop_top": top, "crop_bottom": height - bottom,
                "crop_left": left, "crop_right": width - right}

    def apply(self, img, crop_top=0, crop_bottom=0, crop_left=0, crop_right=0, **params):
        height, width, _ = img.shape
        img = img[crop_top:height - crop_bottom, crop_left:width - crop_right]
        img = pad_with_params(
            img, self.pad, self.pad, self.pad, self.pad, border_mode=cv2.BORDER_CONSTANT, value=self.value)
        return img

    def apply_to_keypoints(self, keypoints, crop_top=0, crop_bottom=0, crop_left=0, crop_right=0, **params):
        if not len(keypoints):  # inference passes keypoints=[]
            return keypoints
        keypoints = keypoints.copy()
        keypoints[:, 0] += self.pad - crop_left
        keypoints[:, 1] += self.pad - crop_top
        return keypoints

    def get_transform_init_args_names(self):
        return ('value', 'pad')


class PadWhite(A.DualTransform):

    def __init__(self, pad_ratio=0.2, p=0.5, value=(255, 255, 255)):
        super(PadWhite, self).__init__(p=p)
        self.pad_ratio = pad_ratio
        self.value = value

    @property
    def targets_as_params(self):
        return ["image"]

    def get_params_dependent_on_data(self, params, data):
        height, width, _ = data["image"].shape
        side = random.randrange(4)
        if side == 0:
            return {'pad_top': int(height * self.pad_ratio * random.random())}
        elif side == 1:
            return {'pad_bottom': int(height * self.pad_ratio * random.random())}
        elif side == 2:
            return {'pad_left': int(width * self.pad_ratio * random.random())}
        return {'pad_right': int(width * self.pad_ratio * random.random())}

    def apply(self, img, pad_top=0, pad_bottom=0, pad_left=0, pad_right=0, **params):
        return pad_with_params(
            img, pad_top, pad_bottom, pad_left, pad_right, border_mode=cv2.BORDER_CONSTANT, value=self.value)

    def apply_to_keypoints(self, keypoints, pad_top=0, pad_bottom=0, pad_left=0, pad_right=0, **params):
        if not len(keypoints):
            return keypoints
        keypoints = keypoints.copy()
        keypoints[:, 0] += pad_left
        keypoints[:, 1] += pad_top
        return keypoints

    def get_transform_init_args_names(self):
        return ('value', 'pad_ratio')


class SaltAndPepperNoise(A.DualTransform):

    def __init__(self, num_dots, value=(0, 0, 0), p=0.5):
        super().__init__(p=p)
        self.num_dots = num_dots
        self.value = value

    def apply(self, img, **params):
        height, width, _ = img.shape
        num_dots = random.randrange(self.num_dots + 1)
        for i in range(num_dots):
            x = random.randrange(height)
            y = random.randrange(width)
            img[x, y] = self.value
        return img

    def apply_to_keypoints(self, keypoints, **params):
        return keypoints

    def get_transform_init_args_names(self):
        return ('value', 'num_dots')


class ResizePad(A.DualTransform):

    def __init__(self, height, width, interpolation=cv2.INTER_LINEAR, value=(255, 255, 255)):
        super(ResizePad, self).__init__(p=1.0)
        self.height = height
        self.width = width
        self.interpolation = interpolation
        self.value = value

    def apply(self, img, interpolation=cv2.INTER_LINEAR, **params):
        h, w, _ = img.shape
        height, width = min(h, self.height), min(w, self.width)
        if (height, width) != (h, w):
            img = cv2.resize(img, dsize=(width, height), interpolation=interpolation)
        h, w, _ = img.shape
        pad_top = (self.height - h) // 2
        pad_bottom = (self.height - h) - pad_top
        pad_left = (self.width - w) // 2
        pad_right = (self.width - w) - pad_left
        img = pad_with_params(
            img,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            border_mode=cv2.BORDER_CONSTANT,
            value=self.value,
        )
        return img


def grid_distortion(img, num_steps=10, xsteps=(), ysteps=(), interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_REFLECT_101, value=None):
    """albumentations 1.1.0 grid_distortion (2.x changed its signature)."""
    height, width = img.shape[:2]

    x_step = width // num_steps
    xx = np.zeros(width, np.float32)
    prev = 0
    for idx in range(num_steps + 1):
        x = idx * x_step
        start = int(x)
        end = int(x) + x_step
        if end > width:
            end = width
            cur = width
        else:
            cur = prev + x_step * xsteps[idx]
        xx[start:end] = np.linspace(prev, cur, end - start)
        prev = cur

    y_step = height // num_steps
    yy = np.zeros(height, np.float32)
    prev = 0
    for idx in range(num_steps + 1):
        y = idx * y_step
        start = int(y)
        end = int(y) + y_step
        if end > height:
            end = height
            cur = height
        else:
            cur = prev + y_step * ysteps[idx]
        yy[start:end] = np.linspace(prev, cur, end - start)
        prev = cur

    map_x, map_y = np.meshgrid(xx, yy)
    return cv2.remap(img, map1=map_x.astype(np.float32), map2=map_y.astype(np.float32), interpolation=interpolation,
                     borderMode=border_mode, borderValue=value)


def normalized_grid_distortion(
        img,
        num_steps=10,
        xsteps=(),
        ysteps=(),
        *args,
        **kwargs
):
    height, width = img.shape[:2]
    xsteps, ysteps = list(xsteps), list(ysteps)

    # compensate for smaller last steps in source image.
    x_step = width // num_steps
    last_x_step = min(width, ((num_steps + 1) * x_step)) - (num_steps * x_step)
    xsteps[-1] *= last_x_step / x_step

    y_step = height // num_steps
    last_y_step = min(height, ((num_steps + 1) * y_step)) - (num_steps * y_step)
    ysteps[-1] *= last_y_step / y_step

    # now normalize such that distortion never leaves image bounds.
    tx = width / math.floor(width / num_steps)
    ty = height / math.floor(height / num_steps)
    xsteps = np.array(xsteps) * (tx / np.sum(xsteps))
    ysteps = np.array(ysteps) * (ty / np.sum(ysteps))

    # do actual distortion.
    return grid_distortion(img, num_steps, xsteps, ysteps, *args, **kwargs)


class NormalizedGridDistortion(A.DualTransform):
    """GridDistortion of albumentations 1.1.0 with steps normalised to stay inside the image (image/mask only)."""

    def __init__(self, num_steps=5, distort_limit=0.3, interpolation=cv2.INTER_LINEAR,
                 border_mode=cv2.BORDER_REFLECT_101, value=None, mask_value=None, p=0.5):
        super().__init__(p=p)
        self.num_steps = num_steps
        self.distort_limit = (-distort_limit, distort_limit) if np.isscalar(distort_limit) else tuple(distort_limit)
        self.interpolation = interpolation
        self.border_mode = border_mode
        self.value = value
        self.mask_value = mask_value

    def get_params(self):
        stepsx = [1 + random.uniform(self.distort_limit[0], self.distort_limit[1]) for _ in range(self.num_steps + 1)]
        stepsy = [1 + random.uniform(self.distort_limit[0], self.distort_limit[1]) for _ in range(self.num_steps + 1)]
        return {"stepsx": stepsx, "stepsy": stepsy}

    def apply(self, img, stepsx=(), stepsy=(), interpolation=cv2.INTER_LINEAR, **params):
        return normalized_grid_distortion(img, self.num_steps, stepsx, stepsy, interpolation, self.border_mode,
                                          self.value)

    def apply_to_mask(self, img, stepsx=(), stepsy=(), **params):
        return normalized_grid_distortion(
            img, self.num_steps, stepsx, stepsy, cv2.INTER_NEAREST, self.border_mode, self.mask_value)

    def get_transform_init_args_names(self):
        return ('num_steps', 'distort_limit', 'interpolation', 'border_mode', 'value', 'mask_value')
