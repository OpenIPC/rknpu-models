# The picture as the camera gives it to the network: stretched to W x H. Used
# for calibration, the gate and the operating points alike.
import cv2


def rgb(path, w, h):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR),
                        cv2.COLOR_BGR2RGB)


# BT.601 full range, what the RV1126's ISP writes and nv12.py undoes.
_KR, _KB = 0.299, 0.114


def nv12(path, w, h):
    """The picture as the camera hands it over: stretched to W x H, NV12. Returns
    the Y plane (H x W) and the UV plane (H/2 x W, U,V pairs), uint8."""
    r, g, b = [c.astype("float64") for c in rgb(path, w, h).transpose(2, 0, 1)]
    kg = 1 - _KR - _KB
    y = _KR * r + kg * g + _KB * b
    u = (b - y) / (2 * (1 - _KB)) + 128
    v = (r - y) / (2 * (1 - _KR)) + 128
    # Chroma for each 2x2 block, its mean, as the ISP's scaler gives it.
    sub = lambda p: p.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    import numpy as np
    uv = np.stack([sub(u), sub(v)], -1).reshape(h // 2, w)
    q = lambda p: np.clip(np.rint(p), 0, 255).astype(np.uint8)
    return q(y), q(uv)


def nv12_to_rgb(y, uv):
    """nv12()'s inverse, as nv12.py computes it in the model: RGB 0..1."""
    import numpy as np
    h, w = y.shape
    u = np.repeat(np.repeat(uv[:, 0::2].astype("float64") - 128, 2, 0), 2, 1)
    v = np.repeat(np.repeat(uv[:, 1::2].astype("float64") - 128, 2, 0), 2, 1)
    yf = y.astype("float64")
    kg = 1 - _KR - _KB
    r = yf + 2 * (1 - _KR) * v
    b = yf + 2 * (1 - _KB) * u
    g = yf - 2 * (1 - _KB) * _KB / kg * u - 2 * (1 - _KR) * _KR / kg * v
    return np.clip(np.stack([r, g, b]) / 255, 0, 1)
