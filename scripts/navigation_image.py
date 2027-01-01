"""Match navigation frames to the calibrated image window before FAST-LIVO."""


def navigation_crop(camera, width, height, compressed_only):
    """Return the explicit sensor crop (x, y, w, h), or None for a normal frame."""
    native = camera['cam_width'], camera['cam_height']
    scaled = tuple(round(v * camera.get('scale', 1)) for v in native)
    if (width, height) in (native, scaled):
        return None
    if compressed_only and camera.get('compressed_center_crop_from') == [width, height]:
        dx, dy = width - native[0], height - native[1]
        if dx >= 0 and dy >= 0 and not (dx % 2 or dy % 2):
            return dx // 2, dy // 2, *native
    raise ValueError(f'图像 {width}x{height} 与标定 {native} 不匹配')
