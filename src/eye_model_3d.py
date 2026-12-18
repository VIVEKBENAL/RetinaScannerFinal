"""
Eye Model viewer: an illustrative 3D eyeball with the photographed retinal
patch and the model's detected lesions placed on it.

Honest limits (also shown in CAPTION):
  * Only lesions DETECTED in the photo are drawn. Nothing is predicted for
    parts of the retina that were not photographed.
  * Positions use an assumed field of view (default 50 degrees) and a simple
    angular mapping, so they are approximate. Depth is not measured.

Coordinates: eye centre is the origin, +z points to the cornea, the back pole
of the retina is at -z. Looking from +z through the pupil matches the
orientation of a normal fundus photograph (image right = +x, image up = +y).
"""
import numpy as np
import plotly.graph_objects as go
from scipy import ndimage as ndi

CAPTION = ("Illustrative orientation view. Positions are approximate, based on "
           "an assumed field of view. Shows detected lesions in this photo only.")

R_RETINA = 0.985      # radius of the retina patch (inner globe surface)
R_LESION = 0.972      # lesions sit just in front of the retina surface
JOIN_Z = 0.83         # where the cornea meets the sclera
CORNEA_C, CORNEA_R = 0.5607, 0.6193   # cornea sphere (front tip at z = 1.18)


# --------------------------------------------------------------------------- #
# geometry helpers (pure functions, covered by tests)
# --------------------------------------------------------------------------- #
def retina_circle(img_rgb, retina=None):
    """Return (cx, cy, radius) in pixels of the circular retinal field."""
    if retina is None:
        gray = img_rgb.max(axis=2)
        retina = ndi.binary_fill_holes(gray > 20)
        lab, n = ndi.label(retina)
        if n == 0:
            raise ValueError("No retina found in the image")
        retina = lab == (1 + np.argmax(ndi.sum(retina, lab, range(1, n + 1))))
    ys, xs = np.nonzero(retina)
    if len(xs) == 0:
        raise ValueError("Empty retina mask")
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    rad = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
    return float(cx), float(cy), float(max(rad, 1.0))


def to_sphere(px, py, circle, fov_deg=50.0, radius=R_RETINA):
    """Pixel coordinates -> 3D points on the retina sphere (azimuthal mapping).

    The image centre maps to the back pole (0, 0, -radius); the edge of the
    retinal circle maps to fov/2 degrees away from it.
    """
    cx, cy, rad = circle
    u = (np.asarray(px, float) - cx) / rad
    v = (np.asarray(py, float) - cy) / rad
    rho = np.clip(np.hypot(u, v), 0, 1)
    theta = rho * np.radians(fov_deg) / 2
    alpha = np.arctan2(-v, u)                      # image "down" is -y
    return (radius * np.sin(theta) * np.cos(alpha),
            radius * np.sin(theta) * np.sin(alpha),
            -radius * np.cos(theta))


def find_optic_disc(img_rgb, circle):
    """Pixel position of the optic disc (large bright blob), or None."""
    cx, cy, rad = circle
    g = img_rgb.astype(float)[..., :2].mean(axis=2)        # red + green
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    inside = np.hypot(xx - cx, yy - cy) < rad * 0.92
    sm = ndi.gaussian_filter(np.where(inside, g, 0), sigma=max(rad * 0.07, 2))
    sm[~inside] = 0
    y, x = np.unravel_index(np.argmax(sm), sm.shape)
    # accept only a clear peak (rejects flat or evenly lit images)
    if sm[y, x] < 1.25 * np.median(sm[inside]):
        return None
    return float(x), float(y)


def _surface(x, y, z, color, opacity, name=None, legend=False, hover=False):
    return go.Surface(x=x, y=y, z=z, showscale=False, opacity=opacity,
                      colorscale=[[0, color], [1, color]], name=name or "",
                      showlegend=legend, hoverinfo="name" if hover else "skip",
                      lighting=dict(ambient=0.85, diffuse=0.5, specular=0.2,
                                    roughness=0.5))


def _globe_traces(show_wire=True):
    a = np.linspace(0, 2 * np.pi, 120)
    t = []
    # sclera (back and sides of the globe)
    psi = np.linspace(np.arccos(JOIN_Z), np.pi, 90)
    P, A = np.meshgrid(psi, a)
    t.append(_surface(np.sin(P) * np.cos(A), np.sin(P) * np.sin(A), np.cos(P),
                      "#dfe7f2", 0.10, "Sclera", True, True))
    # cornea
    psi_c = np.linspace(0, np.arccos((JOIN_Z - CORNEA_C) / CORNEA_R), 40)
    P, A = np.meshgrid(psi_c, a)
    t.append(_surface(CORNEA_R * np.sin(P) * np.cos(A), CORNEA_R * np.sin(P) * np.sin(A),
                      CORNEA_C + CORNEA_R * np.cos(P), "#9ad4ff", 0.16, "Cornea", True, True))
    # iris (annulus with an open pupil), translucent so the retina stays visible
    r = np.linspace(0.17, 0.60, 12)
    Rr, A = np.meshgrid(r, a)
    t.append(_surface(Rr * np.cos(A), Rr * np.sin(A), np.full_like(Rr, 0.74),
                      "#9b6a35", 0.38, "Iris", True, True))
    # lens
    th, ph = np.meshgrid(np.linspace(0, np.pi, 40), a)
    t.append(_surface(0.32 * np.sin(th) * np.cos(ph), 0.32 * np.sin(th) * np.sin(ph),
                      0.60 + 0.13 * np.cos(th), "#cfe8ff", 0.28, "Lens", True, True))
    if show_wire:
        for az in np.linspace(0, 2 * np.pi, 13)[:-1]:
            p = np.linspace(np.arccos(JOIN_Z), np.pi, 60)
            t.append(go.Scatter3d(x=np.sin(p) * np.cos(az), y=np.sin(p) * np.sin(az),
                                  z=np.cos(p), mode="lines", hoverinfo="skip",
                                  showlegend=False,
                                  line=dict(color="rgba(150,185,230,0.28)", width=1.5)))
        for z0 in (-0.7, -0.35, 0.0, 0.4):
            rr = np.sqrt(1 - z0 ** 2)
            t.append(go.Scatter3d(x=rr * np.cos(a), y=rr * np.sin(a), z=np.full_like(a, z0),
                                  mode="lines", hoverinfo="skip", showlegend=False,
                                  line=dict(color="rgba(150,185,230,0.28)", width=1.5)))
    return t


def _nerve_trace(direction, length=0.55, radius=0.075):
    d = direction / np.linalg.norm(direction)
    helper = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, helper); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    s, a = np.meshgrid(np.linspace(1.0, 1.0 + length, 20), np.linspace(0, 2 * np.pi, 40))
    pts = (s[..., None] * d + radius * (np.cos(a)[..., None] * e1 + np.sin(a)[..., None] * e2))
    return _surface(pts[..., 0], pts[..., 1], pts[..., 2], "#efe6c4", 0.85,
                    "Optic nerve", True, True)


def _macula_point(disc_xyz):
    """Approximate macula: about 21 degrees from the disc, towards the back pole."""
    x, y, z = disc_xyz
    lam = np.arctan2(x, -z)                       # angle from back pole, in x-z plane
    eps = np.arcsin(np.clip(y / R_RETINA, -1, 1))
    sign = 1 if lam >= 0 else -1
    lam_m, eps_m = lam - sign * np.radians(21), eps - np.radians(6)
    return (R_RETINA * np.cos(eps_m) * np.sin(lam_m), R_RETINA * np.sin(eps_m),
            -R_RETINA * np.cos(eps_m) * np.cos(lam_m))


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def eye_model_figure(img_rgb, haem, exud, retina=None, fov_deg=50.0,
                     n_rings=90, n_spokes=180, max_pts=4000, show_wire=True,
                     height=620):
    """Build the Eye Model figure.

    img_rgb : uint8 HxWx3 preprocessed fundus image (same one the lesion viewer uses)
    haem, exud : boolean HxW masks from the lesion model (after post-processing)
    Returns (figure, info) where info reports disc detection and point counts.
    """
    img_rgb = np.asarray(img_rgb)
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("img_rgb must be HxWx3")
    haem, exud = np.asarray(haem, bool), np.asarray(exud, bool)
    if haem.shape != img_rgb.shape[:2] or exud.shape != img_rgb.shape[:2]:
        raise ValueError("Masks must have the same height and width as the image")
    h, w = img_rgb.shape[:2]
    circle = retina_circle(img_rgb, retina)

    # retina patch: polar grid, so the circular photo needs no clipping
    rho = np.linspace(0, 1, n_rings)
    beta = np.linspace(0, 2 * np.pi, n_spokes, endpoint=False)
    Rho, Beta = np.meshgrid(rho, beta, indexing="ij")
    px = circle[0] + Rho * circle[2] * np.cos(Beta)
    py = circle[1] + Rho * circle[2] * np.sin(Beta)
    X, Y, Z = to_sphere(px, py, circle, fov_deg)
    ix = np.clip(np.rint(px).astype(int), 0, w - 1)
    iy = np.clip(np.rint(py).astype(int), 0, h - 1)
    col = img_rgb[iy, ix].reshape(-1, 3)
    i0, j0 = np.meshgrid(np.arange(n_rings - 1), np.arange(n_spokes), indexing="ij")
    a_ = i0 * n_spokes + j0
    b_ = i0 * n_spokes + (j0 + 1) % n_spokes
    c_ = (i0 + 1) * n_spokes + j0
    d_ = (i0 + 1) * n_spokes + (j0 + 1) % n_spokes
    fig = go.Figure(_globe_traces(show_wire))
    fig.add_trace(go.Mesh3d(
        x=X.ravel(), y=Y.ravel(), z=Z.ravel(),
        i=np.r_[a_.ravel(), b_.ravel()], j=np.r_[b_.ravel(), d_.ravel()],
        k=np.r_[c_.ravel(), c_.ravel()], vertexcolor=col, flatshading=True,
        name="Photographed retina", showlegend=True, hoverinfo="skip",
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0)))

    info = dict(fov_deg=fov_deg, disc_found=False, haemorrhage_points=0, exudate_points=0)
    disc = find_optic_disc(img_rgb, circle)
    if disc is not None:
        dxyz = np.array([v.item() for v in to_sphere(disc[0], disc[1], circle, fov_deg)])
        fig.add_trace(_nerve_trace(dxyz))
        mx, my, mz = _macula_point(dxyz)
        fig.add_trace(go.Scatter3d(
            x=[mx], y=[my], z=[mz], mode="markers", name="Macula (approximate)",
            marker=dict(size=9, symbol="circle-open", color="#ffb347",
                        line=dict(width=3, color="#ffb347")), hoverinfo="name"))
        info.update(disc_found=True, disc_px=disc)

    rng = np.random.default_rng(0)
    for key, name, m, color in (("haemorrhage_points", "Haemorrhages", haem, "#ff2d2d"),
                                ("exudate_points", "Hard exudates", exud, "#ffd400")):
        yy, xx = np.nonzero(m)
        yy_c, xx_c = yy.astype(float), xx.astype(float)
        keep = np.hypot(xx_c - circle[0], yy_c - circle[1]) <= circle[2]
        yy, xx = yy[keep], xx[keep]
        if len(xx) > max_pts:
            s = rng.choice(len(xx), max_pts, replace=False)
            yy, xx = yy[s], xx[s]
        info[key] = int(len(xx))
        lx, ly, lz = to_sphere(xx, yy, circle, fov_deg, R_LESION)
        fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="markers", name=name,
                                   marker=dict(size=3, color=color), hoverinfo="name"))

    ax = dict(visible=False, range=[-1.7, 1.7])
    views = {"Oblique": (1.9, 0.75, 1.7), "Through the pupil": (0.45, 0.3, 2.7),
             "Side": (3.0, 0.2, 0.2), "From behind": (-1.6, 0.8, -2.0)}
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#d7e3f4"),
        legend=dict(orientation="h", y=0, x=0.5, xanchor="center", itemsizing="constant"),
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="cube", bgcolor="#05070d",
                   camera=dict(eye=dict(x=1.9, y=0.75, z=1.7), up=dict(x=0, y=1, z=0))),
        updatemenus=[dict(type="buttons", direction="right", x=0.5, xanchor="center",
                          y=1.0, yanchor="bottom", bgcolor="#0f1b33",
                          font=dict(color="#d7e3f4"),
                          buttons=[dict(label=k, method="relayout",
                                        args=[{"scene.camera.eye": dict(x=v[0], y=v[1], z=v[2]),
                                               "scene.camera.up": dict(x=0, y=1, z=0)}])
                                   for k, v in views.items()])])
    return fig, info


if __name__ == "__main__":                       # synthetic preview only
    r = np.random.default_rng(1)
    S = 512
    yy, xx = np.mgrid[:S, :S]
    ret = np.hypot(xx - S / 2, yy - S / 2) <= S / 2 - 4
    img = np.zeros((S, S, 3), np.uint8)
    img[ret] = (175, 95, 40)
    img[np.hypot(xx - 120, yy - 235) < 30] = (250, 235, 170)     # optic disc (left)
    img[np.hypot(xx - 300, yy - 262) < 22] = (130, 60, 25)       # macula
    def blobs(k, s):
        m = np.zeros((S, S), bool)
        for _ in range(k):
            cy, cx = r.integers(90, 430, 2); m |= np.hypot(yy - cy, xx - cx) < s
        return m & ret
    fig, info = eye_model_figure(img, blobs(25, 7), blobs(60, 3))
    fig.update_layout(title=dict(text="DEMO: SYNTHETIC IMAGE AND MASKS, NOT YOUR MODEL",
                                 font=dict(color="#ffb347", size=14)))
    fig.write_html("eye_model_preview.html", include_plotlyjs=True)
    print(info)
