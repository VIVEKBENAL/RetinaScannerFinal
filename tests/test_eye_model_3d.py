import numpy as np, pytest
from src.eye_model_3d import (to_sphere, retina_circle, find_optic_disc,
                          eye_model_figure, R_RETINA, R_LESION)

def _img(S=256):
    yy, xx = np.mgrid[:S, :S]
    ret = np.hypot(xx - S/2, yy - S/2) <= S/2 - 2
    img = np.zeros((S, S, 3), np.uint8); img[ret] = (170, 90, 40)
    img[np.hypot(xx - 60, yy - 120) < 16] = (250, 235, 170)
    return img, ret

def test_centre_maps_to_back_pole():
    x, y, z = to_sphere(100, 100, (100, 100, 50))
    assert abs(x) < 1e-9 and abs(y) < 1e-9 and z == pytest.approx(-R_RETINA)

def test_edge_is_half_fov_from_pole():
    x, y, z = to_sphere(150, 100, (100, 100, 50), fov_deg=50)
    ang = np.degrees(np.arccos(-z / R_RETINA))
    assert ang == pytest.approx(25) and x > 0           # image right -> +x

def test_image_up_is_plus_y():
    _, y, _ = to_sphere(100, 60, (100, 100, 50))
    assert y > 0

def test_points_lie_on_sphere():
    px, py = np.random.rand(2, 200) * 200
    x, y, z = to_sphere(px, py, (100, 100, 100), radius=R_LESION)
    assert np.allclose(np.sqrt(x**2 + y**2 + z**2), R_LESION)

def test_circle_and_disc_detection():
    img, ret = _img()
    cx, cy, r = retina_circle(img)
    assert abs(cx - 128) < 3 and abs(r - 126) < 4
    dx, dy = find_optic_disc(img, (cx, cy, r))
    assert abs(dx - 60) < 10 and abs(dy - 120) < 10

def test_flat_image_has_no_disc():
    img, ret = _img(); img[img[..., 0] > 200] = (170, 90, 40)
    assert find_optic_disc(img, retina_circle(img)) is None

def test_figure_builds_and_counts():
    img, ret = _img(); m = np.zeros(ret.shape, bool); m[100:104, 150:154] = True
    fig, info = eye_model_figure(img, m, np.zeros_like(m))
    assert info["haemorrhage_points"] == 16 and info["exudate_points"] == 0
    assert info["disc_found"]

def test_empty_masks_ok_and_shape_check():
    img, ret = _img(); z = np.zeros(ret.shape, bool)
    eye_model_figure(img, z, z)
    with pytest.raises(ValueError):
        eye_model_figure(img, z[:10], z)
