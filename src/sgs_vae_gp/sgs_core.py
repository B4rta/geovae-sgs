import os, re, math, time, json, warnings
from collections import defaultdict
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Load settings (keeps original variable names/semantics)
# -----------------------------------------------------------------------------
try:
    from .settings import *
except ImportError:
    from settings import *

# ---- Cross-platform path helpers (Windows & macOS) ----
PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(PROJECT_ROOT, p))


def _auto_num_threads() -> int:
    if isinstance(NUM_THREADS, int) and NUM_THREADS > 0:
        return NUM_THREADS
    cpu = os.cpu_count() or 1
    return max(1, cpu // 2)


RUNTIME_NUM_THREADS = _auto_num_threads()

# Thread/env hygiene on all OSes
os.environ["OMP_NUM_THREADS"] = str(RUNTIME_NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(RUNTIME_NUM_THREADS)
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(RUNTIME_NUM_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(RUNTIME_NUM_THREADS))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")  # suppresses some macOS OMP warnings

warnings.filterwarnings("ignore", message="The optimal value found for dimension")
warnings.filterwarnings("ignore", category=UserWarning)

import random
random.seed(SEED)
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.set_num_threads(RUNTIME_NUM_THREADS)

# CUDA / Apple MPS / CPU device selection
if torch.cuda.is_available():
    device = torch.device("cuda")
    dev_name = f"CUDA ({torch.cuda.get_device_name(0)})"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = torch.device("mps")
    dev_name = "Apple MPS"
else:
    device = torch.device("cpu")
    dev_name = "CPU"
print(f"Device: {dev_name} | Threads: {RUNTIME_NUM_THREADS}")

from scipy.interpolate import griddata
from scipy.stats import norm
from scipy.linalg import solve_triangular

# sklearn bits
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.model_selection import KFold
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel, Matern

# =============================================================================
# IO helpers
# =============================================================================
def ensure_dir(p):
    if p and not os.path.isabs(p):
        p = _resolve_path(p)
    os.makedirs(p, exist_ok=True)


def write_xyz_dual(path, rows, names=("ln_qc_mean", "ln_qc_std")):
    path = _resolve_path(path)
    ensure_dir(os.path.dirname(path))
    a, b = names
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# X Y Z {a} {b}\n")
        for x, y, z, m, s in rows:
            f.write(f"{x:.3f} {y:.3f} {z:.3f} {m:.6f} {s:.6f}\n")


def write_xyz_summary(path, rows, names=("ln_qc_mean", "ln_qc_median", "ln_qc_std")):
    path = _resolve_path(path)
    ensure_dir(os.path.dirname(path))
    a, b, c = names
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# X Y Z {a} {b} {c}\n")
        for x, y, z, m, med, s in rows:
            f.write(f"{x:.3f} {y:.3f} {z:.3f} {m:.6f} {med:.6f} {s:.6f}\n")


def _color_from_scalar(v, vmin, vmax):
    if vmax <= vmin:
        return 128, 128, 128
    t = (v - vmin) / (vmax - vmin)
    t = 0 if t < 0 else (1 if t > 1 else t)
    g = int(round(255 * t))
    return g, g, g


def write_ply_voxel_mesh_dual(path, rows, dx, dy, dz,
                              names=("ln_qc_mean", "ln_qc_std"),
                              color_by="mean"):
    path = _resolve_path(path)
    rows = list(rows)
    nvox = len(rows)
    if nvox == 0:
        return
    sel = 3 if color_by == "mean" else 4
    vals = [r[sel] for r in rows]
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    n_verts = nvox * 8
    n_faces = nvox * 12
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    cube_tris = [
        (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
        (0, 5, 1), (0, 4, 5), (3, 2, 6), (3, 6, 7),
        (0, 3, 7), (0, 7, 4), (1, 6, 2), (1, 5, 6),
    ]
    ensure_dir(os.path.dirname(path))
    a, b = names
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n_verts}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"property float {a}\n")
        f.write(f"property float {b}\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {n_faces}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for (cx, cy, cz, m, s) in rows:
            pts = [
                (cx - hx, cy - hy, cz - hz),
                (cx + hx, cy - hy, cz - hz),
                (cx + hx, cy + hy, cz - hz),
                (cx - hx, cy + hy, cz - hz),
                (cx - hx, cy - hy, cz + hz),
                (cx + hx, cy - hy, cz + hz),
                (cx + hx, cy + hy, cz + hz),
                (cx - hx, cy + hy, cz + hz),
            ]
            r, g, b = _color_from_scalar((m if sel == 3 else s), vmin, vmax)
            for px, py, pz in pts:
                f.write(f"{px:.3f} {py:.3f} {pz:.3f} {m:.6f} {s:.6f} {r} {g} {b}\n")
        base = 0
        for _ in rows:
            for (i, j, k) in cube_tris:
                f.write(f"3 {base + i} {base + j} {base + k}\n")
            base += 8


# =============================================================================
# geometry utils
# =============================================================================
def convex_hull(points):
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def points_in_polygon_mask(xx, yy, poly):
    x = xx.ravel()
    y = yy.ravel()
    n = len(poly)
    inside = np.zeros_like(x, dtype=bool)
    xj, yj = poly[-1, 0], poly[-1, 1]
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi)
        inside ^= cond
        xj, yj = xi, yi
    return inside.reshape(xx.shape)


def point_in_polygon(pt, poly):
    x, y = float(pt[0]), float(pt[1])
    n = len(poly)
    inside = False
    xj, yj = poly[-1, 0], poly[-1, 1]
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        cond = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi)
        inside ^= cond
        xj, yj = xi, yi
    return inside


def _seg_distance(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    vv = vx * vx + vy * vy
    if vv <= 1e-30:
        dx, dy = px - ax, py - ay
        return math.hypot(dx, dy)
    t = (wx * vx + wy * vy) / vv
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    cx, cy = ax + t * vx, ay + t * vy
    dx, dy = px - cx, py - cy
    return math.hypot(dx, dy)


def point_to_poly_min_dist(pt, poly):
    px, py = float(pt[0]), float(pt[1])
    dmin = float("inf")
    for i in range(len(poly)):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % len(poly)]
        d = _seg_distance(px, py, ax, ay, bx, by)
        if d < dmin:
            dmin = d
    return dmin


def inner_mask_for_coords(coords, hull_poly, margin):
    if hull_poly is None or len(hull_poly) < 3:
        return np.ones((coords.shape[0],), dtype=bool)
    out = np.zeros((coords.shape[0],), dtype=bool)
    for i, (x, y) in enumerate(coords):
        inside = point_in_polygon((x, y), hull_poly)
        if not inside:
            out[i] = False
        else:
            d = point_to_poly_min_dist((x, y), hull_poly)
            out[i] = (d > margin)
    return out


# =============================================================================
# column standardizer
# =============================================================================
def standardize_profile_columns(df):
    ren = {}
    for zc in ("Real Height", "Real_Height", "RealHeight", "Z"):
        if zc in df.columns:
            ren[zc] = "z"
    if "ln(qc)" in df.columns:
        ren["ln(qc)"] = "ln_qc"
    if "lnqc" in df.columns:
        ren["lnqc"] = "ln_qc"
    if "Ln(qc)" in df.columns:
        ren["Ln(qc)"] = "ln_qc"
    if "Layer_ID" in df.columns:
        ren["Layer_ID"] = "ID"
    if "layer" in df.columns:
        ren["layer"] = "ID"
    return df.rename(columns=ren)


# =============================================================================
# META parsing
# =============================================================================
def parse_meta(meta_path):
    mdf = pd.read_csv(meta_path)
    id_col = None
    for c in mdf.columns:
        if str(c).strip().lower() in ("cpt", "id", "site", "name", "hole", "point"):
            id_col = c
            break
    if id_col is None:
        id_col = mdf.columns[0]

    def pick(cands):
        low = {c.lower(): c for c in mdf.columns}
        for s in cands:
            if s in mdf.columns:
                return s
            if s.lower() in low:
                return low[s.lower()]
        return None

    x_col = pick(["X", "E", "Easting", "Lon", "Longitude"])
    y_col = pick(["Y", "N", "Northing", "Lat", "Latitude"])
    ztop_col = pick(["z", "z_top", "ztop", "surface"])
    depth_col = pick(["depth", "total_depth", "penetration"])
    zbot_col = pick(["z_bot", "zbot", "bottom"])
    int_cols = [c for c in mdf.columns if re.match(r"^z_\d+to\d+$", str(c))]
    int_cols_sorted = sorted(int_cols, key=lambda s: int(re.findall(r"\d+", s)[0]))
    meta = {}
    for _, r in mdf.iterrows():
        cid = str(r[id_col]).strip()
        if cid == "" or cid.lower() == "nan":
            continue
        rec = {}
        rec["x"] = float(pd.to_numeric(r.get(x_col), errors="coerce")) if x_col else None
        rec["y"] = float(pd.to_numeric(r.get(y_col), errors="coerce")) if y_col else None
        ztop = float(pd.to_numeric(r.get(ztop_col), errors="coerce")) if ztop_col else None
        depth = float(pd.to_numeric(r.get(depth_col), errors="coerce")) if depth_col else None
        zbot = float(pd.to_numeric(r.get(zbot_col), errors="coerce")) if zbot_col else None
        if zbot is None and (ztop is not None) and (depth is not None) and np.isfinite(ztop) and np.isfinite(depth):
            zbot = ztop - depth
        rec["z_top"] = ztop
        rec["z_bot"] = zbot
        rec["interfaces"] = {}
        for c in int_cols_sorted:
            v = r.get(c)
            if isinstance(v, str) and v.strip().lower() == "-inf":
                continue
            vv = float(pd.to_numeric(v, errors="coerce"))
            if np.isfinite(vv):
                rec["interfaces"][c] = vv
        meta[cid] = rec
    all_if_names = sorted({k for v in meta.values() for k in v["interfaces"].keys()},
                          key=lambda s: int(re.findall(r"\d+", s)[0]))
    num_layers = len(all_if_names) + 1 if all_if_names else 1
    return meta, all_if_names, num_layers


# =============================================================================
# Normal-Score (NS) transform
# =============================================================================
class NormalScore:
    def __init__(self, values, eps=5e-4):
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        # winsorize for tail robustness
        if v.size > 0 and NS_WINSOR_QUANTILES is not None:
            lo_q, hi_q = NS_WINSOR_QUANTILES
            lo = np.nanpercentile(v, lo_q * 100.0)
            hi = np.nanpercentile(v, hi_q * 100.0)
            v = np.clip(v, lo, hi)
        v = np.unique(v)
        if v.size < 3:
            self.v_sorted = np.array([-1.0, 0.0, 1.0], float)
            self.p_grid = np.array([eps, 0.5, 1 - eps], float)
            self.z_grid = norm.ppf(self.p_grid)
            self._lin = True
            self._vmin = np.min(values) if v.size > 0 else 0.0
            self._vmax = np.max(values) if v.size > 0 else 1.0
            return
        self._lin = False
        self.eps = float(eps)
        self.v_sorted = np.sort(v)
        n = self.v_sorted.size
        ranks = np.arange(1, n + 1, dtype=float)
        self.p_grid = np.clip(ranks / (n + 1.0), eps, 1.0 - eps)
        self.z_grid = norm.ppf(self.p_grid)

    def forward(self, vals):
        vals = np.asarray(vals, float)
        if getattr(self, "_lin", False):
            a = self._vmin
            b = self._vmax
            if b <= a:
                return (vals * 0.0)
            p = np.clip((vals - a) / (b - a), self.p_grid[0], self.p_grid[-1])
            return norm.ppf(p)
        if NS_WINSOR_QUANTILES is not None and vals.size > 0:
            lo = self.v_sorted[0]
            hi = self.v_sorted[-1]
            vals = np.clip(vals, lo, hi)
        return np.interp(vals, self.v_sorted, self.z_grid,
                         left=self.z_grid[0], right=self.z_grid[-1])

    def inverse(self, zvals):
        zvals = np.asarray(zvals, float)
        if getattr(self, "_lin", False):
            a = self._vmin
            b = self._vmax
            p = np.clip(norm.cdf(zvals), self.p_grid[0], self.p_grid[-1])
            return a + p * (b - a)
        p = np.clip(norm.cdf(zvals), self.p_grid[0], self.p_grid[-1])
        return np.interp(p, self.p_grid, self.v_sorted,
                         left=self.v_sorted[0], right=self.v_sorted[-1])


# =============================================================================
# VAE (PyTorch MLP)
# =============================================================================
class LayerVAE(torch.nn.Module):
    def __init__(self, input_dim, latent_dim, hidden, dropout_p=0.1):
        super().__init__()
        self.enc = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden), torch.nn.ReLU(),
            torch.nn.Dropout(dropout_p),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.ReLU(),
            torch.nn.Dropout(dropout_p)
        )
        self.mu = torch.nn.Linear(hidden // 2, latent_dim)
        self.logvar = torch.nn.Linear(hidden // 2, latent_dim)
        self.dec = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden // 2), torch.nn.ReLU(),
            torch.nn.Dropout(dropout_p),
            torch.nn.Linear(hidden // 2, hidden), torch.nn.ReLU(),
            torch.nn.Dropout(dropout_p),
            torch.nn.Linear(hidden, input_dim)
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x, kl_w=0.1, amp=False):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        out = self.decode(z)
        rec = torch.nn.functional.mse_loss(out, x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = rec + kl_w * kl
        return loss, rec.detach(), kl.detach(), out, mu, logvar


def _kl_weight_epoch(ep, base_w, start_frac, warmup_epochs):
    if warmup_epochs <= 0:
        return base_w
    w0 = base_w * float(start_frac)
    t = min(1.0, max(0.0, ep / float(warmup_epochs)))
    return w0 + t * (base_w - w0)


# =============================================================================
# CPT loading & layer datasets
# =============================================================================
def load_all_cpts(data_root, meta):
    data_root = _resolve_path(data_root)
    files = [f for f in os.listdir(data_root) if f.lower().endswith(".csv") and f != META_CSV_NAME]
    cpt_map = {}
    for f in files:
        cid_guess = os.path.splitext(f)[0]
        try_ids = [cid_guess]
        m = re.match(r"^(\S+?)_(?:S?CPT)$", cid_guess, flags=re.IGNORECASE)
        if m:
            try_ids.append(m.group(1))
        chosen = None
        for tid in try_ids:
            if tid in meta:
                chosen = tid
                break
        if chosen is None:
            continue
        path = os.path.join(data_root, f)
        try:
            df = pd.read_csv(path)
        except Exception as e:
            if DEBUG:
                print(f"[WARN] Cannot read {f}: {e}")
            continue
        df = standardize_profile_columns(df)
        if "z" not in df.columns:
            if "h" in df.columns and np.isfinite(meta[chosen].get("z_top", np.nan)):
                ztop = meta[chosen]["z_top"]
                df["z"] = ztop - pd.to_numeric(df["h"], errors="coerce")
            else:
                if DEBUG:
                    print(f"[WARN] {f}: missing z/height; skip.")
                continue
        df["z"] = pd.to_numeric(df["z"], errors="coerce")
        df = df[df["z"].notna()].copy()
        if df.empty:
            if DEBUG:
                print(f"[WARN] {f}: empty z after cleaning; skip.")
            continue
        if "ln_qc" not in df.columns:
            qc_col = None
            for c in df.columns:
                if c.lower() == "qc":
                    qc_col = c
                    break
            if qc_col and (pd.to_numeric(df[qc_col], errors="coerce") > 0).any():
                df["ln_qc"] = np.log(pd.to_numeric(df[qc_col], errors="coerce").clip(lower=1e-6))
            else:
                if DEBUG:
                    print(f"[WARN] {f}: no ln_qc or qc; skip.")
                continue
        df["ln_qc"] = pd.to_numeric(df["ln_qc"], errors="coerce")
        df = df[df["ln_qc"].notna()].copy()
        if df.empty:
            if DEBUG:
                print(f"[WARN] {f}: ln_qc all NaN; skip.")
            continue
        if "fs" in df.columns:
            df["fs"] = pd.to_numeric(df["fs"], errors="coerce")
        if "qc" in df.columns:
            df["qc"] = pd.to_numeric(df["qc"], errors="coerce")
        if "u" in df.columns:
            df["u"] = pd.to_numeric(df["u"], errors="coerce")
        if "Rf" in df.columns:
            df["Rf"] = pd.to_numeric(df["Rf"], errors="coerce")
        if "Ic" in df.columns:
            df["Ic"] = pd.to_numeric(df["Ic"], errors="coerce")
        if "ID" in df.columns:
            df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
        df.sort_values("z", ascending=False, inplace=True)
        keep_cols = ["z", "ln_qc"]
        for extra in ("qc", "fs", "u", "Rf", "Ic", "ID"):
            if extra in df.columns:
                keep_cols.append(extra)
        cpt_map[chosen] = df[keep_cols].reset_index(drop=True)
    if DEBUG:
        print(f"[INFO] Loaded CPT/SCPT files: {len(cpt_map)} matched to meta.")
    return cpt_map


def segment_layer_profile(df, z_top, z_bot):
    if not np.isfinite(z_top) or not np.isfinite(z_bot) or z_bot >= z_top:
        return None
    z = df["z"].to_numpy(float)
    v = df["ln_qc"].to_numpy(float)
    mask = (z <= z_top + 1e-6) & (z >= z_bot - 1e-6)
    if not mask.any():
        return None
    zz = z[mask]
    vv = v[mask]
    if zz[0] < z_top:
        vt = np.interp(z_top, zz[::-1], vv[::-1])
        zz = np.insert(zz, 0, z_top)
        vv = np.insert(vv, 0, vt)
    if zz[-1] > z_bot:
        vb = np.interp(z_bot, zz[::-1], vv[::-1])
        zz = np.append(zz, z_bot)
        vv = np.append(vv, vb)
    order = np.argsort(zz)[::-1]
    return zz[order], vv[order]


def resample_relative(z_seg, v_seg, n_points):
    z_top, z_bot = float(z_seg[0]), float(z_seg[-1])
    th = z_top - z_bot
    if th <= 0:
        return None
    rel_known = (z_top - z_seg) / th
    rel_target = np.linspace(0.0, 1.0, n_points)
    v_res = np.interp(rel_target, rel_known, v_seg)
    return v_res.astype(np.float32), th


def build_layer_datasets(meta, interfaces, num_layers, cpt_map, n_points):
    layer_profiles_raw = {l: [] for l in range(1, num_layers + 1)}
    layer_coords = {l: [] for l in range(1, num_layers + 1)}
    layer_cpt_ids = {l: [] for l in range(1, num_layers + 1)}
    for cid, rec in meta.items():
        if cid not in cpt_map:
            continue
        x, y = rec.get("x", None), rec.get("y", None)
        if (x is None) or (y is None) or (not np.isfinite(x)) or (not np.isfinite(y)):
            if DEBUG:
                print(f"[WARN] {cid}: missing X/Y in meta; skip.")
            continue
        z_top, z_bot = rec.get("z_top", None), rec.get("z_bot", None)
        if z_top is None or z_bot is None or not np.isfinite(z_top) or not np.isfinite(z_bot) or (z_bot >= z_top):
            if DEBUG:
                print(f"[WARN] {cid}: bad top/bot in meta; skip.")
            continue
        z_if = []
        for name in interfaces:
            v = rec["interfaces"].get(name, None)
            z_if.append(float(v) if (v is not None and np.isfinite(v)) else None)
        df = cpt_map[cid]
        for l in range(1, num_layers + 1):
            top = z_top if l == 1 else z_if[l - 2]
            bot = z_if[l - 1] if l < num_layers else z_bot
            if (top is None) or (bot is None) or (not np.isfinite(top)) or (not np.isfinite(bot)) or (bot >= top):
                continue
            seg = segment_layer_profile(df, top, bot)
            if seg is None:
                continue
            zz, vv = seg
            res = resample_relative(zz, vv, n_points)
            if res is None:
                continue
            v_res, _ = res
            layer_profiles_raw[l].append(v_res)
            layer_coords[l].append([x, y])
            layer_cpt_ids[l].append(cid)
    layer_profiles_ns = {}
    layer_ns = {}
    for l in range(1, num_layers + 1):
        if len(layer_profiles_raw[l]) == 0:
            layer_profiles_ns[l] = np.zeros((0, n_points), np.float32)
            layer_coords[l] = np.zeros((0, 2), np.float32)
            layer_ns[l] = NormalScore(np.array([0.0, 1.0, 2.0]))
            continue
        Xraw = np.vstack(layer_profiles_raw[l]).astype(np.float32)
        # Tail-aware winsorization before NS
        if NS_WINSOR_QUANTILES is not None:
            lo_q, hi_q = NS_WINSOR_QUANTILES
            lo = np.nanpercentile(Xraw, lo_q * 100.0)
            hi = np.nanpercentile(Xraw, hi_q * 100.0)
            Xclip = np.clip(Xraw, lo, hi)
        else:
            Xclip = Xraw
        ns = NormalScore(Xclip.ravel())
        Xns = ns.forward(Xclip).astype(np.float32)
        layer_profiles_ns[l] = Xns
        layer_coords[l] = np.array(layer_coords[l], np.float32)
        layer_ns[l] = ns
        if DEBUG:
            mu = float(np.mean(Xns))
            sd = float(np.std(Xns))
            print(f"[LAYER {l}] CPTs={Xraw.shape[0]}  NS mean~{mu:.3f} std~{sd:.3f}")
    return layer_profiles_ns, layer_profiles_raw, layer_coords, layer_ns, layer_cpt_ids


# =============================================================================
# Train VAE per layer (NS space)
# =============================================================================
def train_vaes(layer_profiles_ns, layer_coords, input_points, latent_dim, hidden, lr, epochs,
               kl_w, patience, hull_poly=None, inner_margin=0.0):
    """
    Validation (20%) is restricted to 'inner' CPTs (away from hull by 'inner_margin').
    If no inner points exist for a layer, we fall back to a minimal 1-sample validation from all.
    """
    vae_models = {}
    for l, X in layer_profiles_ns.items():
        n = X.shape[0]
        if n < 2:
            if DEBUG:
                print(f"[LAYER {l}] Not enough profiles ({n}).")
            continue

        coords_l = layer_coords.get(l, np.zeros((0, 2), np.float32))
        if coords_l.shape[0] != n:
            coords_l = np.zeros((n, 2), np.float32)

        inner_mask = inner_mask_for_coords(coords_l, hull_poly, inner_margin)
        eligible = np.where(inner_mask)[0].astype(int)

        n_val_target = max(1, int(0.2 * n))
        if eligible.size == 0:
            if DEBUG:
                print(f"[LAYER {l}] WARNING: no inner CPTs for VAE validation; "
                      f"falling back to 1 random sample from all ({n}).")
            val_idx = np.array([np.random.randint(0, n)], dtype=int)
        else:
            np.random.shuffle(eligible)
            val_idx = eligible[:min(n_val_target, eligible.size)]
            if val_idx.size < 1:
                val_idx = eligible[:1]

        tr_mask = np.ones((n,), dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = np.where(tr_mask)[0]
        if tr_idx.size < 1:
            tr_idx = np.setdiff1d(np.arange(n), val_idx)

        Xtr = torch.tensor(X[tr_idx], dtype=torch.float32, device=device)
        Xva = torch.tensor(X[val_idx], dtype=torch.float32, device=device)

        model = LayerVAE(input_points, latent_dim, hidden, dropout_p=DROPOUT_P).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

        # optional cosine scheduler
        if LR_SCHEDULER.lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        else:
            scheduler = None

        scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

        best_val = float("inf")
        best_state = None
        no_imp = 0
        for ep in range(epochs):
            model.train()
            kl_this = _kl_weight_epoch(ep, kl_w, KL_ANNEAL_START, KL_ANNEAL_EPOCHS)
            if Xtr.shape[0] > 0:
                idx = torch.randperm(Xtr.shape[0], device=device) if Xtr.shape[0] > BATCH_SIZE else torch.arange(Xtr.shape[0], device=device)
                for s in range(0, Xtr.shape[0], BATCH_SIZE):
                    e = min(Xtr.shape[0], s + BATCH_SIZE)
                    xb = Xtr[idx[s:e]]
                    opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=(USE_AMP and device.type == "cuda")):
                        loss, rec, kl, _, _, _ = model(xb, kl_w=kl_this)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        if CLIP_GRAD_NORM and CLIP_GRAD_NORM > 0:
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        if CLIP_GRAD_NORM and CLIP_GRAD_NORM > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                        opt.step()
            # val
            model.eval()
            with torch.no_grad():
                loss_va, _, _, _, _, _ = model(Xva, kl_w=kl_this)
                vloss = float(loss_va.item())
            if scheduler is not None:
                scheduler.step()
            if vloss + 1e-6 < best_val:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    if DEBUG:
                        print(f"[LAYER {l}] Early stop @ epoch {ep + 1} (val={best_val:.4f}).")
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        vae_models[l] = model
        if DEBUG:
            print(f"[LAYER {l}] VAE trained. Best val_loss={best_val:.4f} "
                  f"| val_n={len(val_idx)} (inner-only)")
    return vae_models


# =============================================================================
# Encode CPT -> latent
# =============================================================================
def encode_latents_per_layer(vae_models, layer_profiles_ns, layer_coords):
    layer_latents = {}
    for l, model in vae_models.items():
        X = layer_profiles_ns[l]
        if X.shape[0] == 0:
            continue
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32, device=device)
            # Use encoder mean as latent code (deterministic)
            mu, _ = model.encode(xt)
            z = mu.detach().cpu().numpy()
        layer_latents[l] = (z, layer_coords[l])
        if DEBUG:
            print(f"[LAYER {l}] Encoded latents: {z.shape}")
    return layer_latents


# =============================================================================
# Anisotropy & spatial kernels
# =============================================================================
def _rotate_2d(xy, angle_deg):
    if angle_deg == 0.0:
        return xy
    ang = np.deg2rad(angle_deg)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]], float)
    return xy.dot(R.T)


def _cv_score_for_kernel_angle(xy, Z, kernel_name, angle_deg, n_restarts, folds=4, random_state=SEED):
    """
    Compute mean CV-NLL across ALL latent dims in Z for a given angle+kernel.
    """
    kf = KFold(n_splits=max(2, min(folds, len(xy))), shuffle=True, random_state=random_state)
    losses = []
    xy_rot = _rotate_2d(xy, angle_deg)
    for tr, va in kf.split(xy_rot):
        Xtr, Xva = xy_rot[tr], xy_rot[va]
        Ztr, Zva = Z[tr], Z[va]
        base = {'rbf': RBF(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4)),
                'matern05': Matern(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4), nu=0.5),
                'matern15': Matern(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4), nu=1.5),
                'matern25': Matern(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4), nu=2.5)}.get(kernel_name, RBF())
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(noise_level=GP_NOISE_LEVEL, noise_level_bounds=(1e-9, 1e-2))
        dim_losses = []
        for j in range(Z.shape[1]):
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          n_restarts_optimizer=n_restarts, random_state=random_state + j)
            gp.fit(Xtr, Ztr[:, j])
            mu_pred, std_pred = gp.predict(Xva, return_std=True)
            std_pred = np.maximum(std_pred, 1e-6)
            nll = 0.5 * np.mean(((Zva[:, j] - mu_pred) / std_pred) ** 2 + 2 * np.log(std_pred) + np.log(2 * np.pi))
            dim_losses.append(float(nll))
        losses.append(float(np.mean(dim_losses)))
    return float(np.mean(losses)) if losses else 1e9


def _expand_angle_set(base_angles):
    cand = set()
    for a in base_angles:
        for da in (0, 15, -15):
            cand.add(((a + da) % 180 + 180) % 180)
            cand.add(((a + da + 90) % 180 + 180) % 180)
    cand.update([0.0, 90.0])
    return sorted({round(float(c), 1) for c in cand})


def _make_kernel(name, noise_level):
    if name == "rbf":
        base = RBF(length_scale=np.array([30.0, 30.0], float), length_scale_bounds=(1e-1, 1e4))
    elif name == "matern05":
        base = Matern(length_scale=np.array([30.0, 30.0], float), length_scale_bounds=(1e-1, 1e4), nu=0.5)
    elif name == "matern15":
        base = Matern(length_scale=np.array([30.0, 30.0], float), length_scale_bounds=(1e-1, 1e4), nu=1.5)
    elif name == "matern25":
        base = Matern(length_scale=np.array([30.0, 30.0], float), length_scale_bounds=(1e-1, 1e4), nu=2.5)
    else:
        base = RBF(length_scale=np.array([30.0, 30.0], float), length_scale_bounds=(1e-1, 1e4))
    return ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(noise_level=noise_level, noise_level_bounds=(1e-9, 1e-2))


def _freeze_kernel_like(k):
    if hasattr(k, "k1") and hasattr(k, "k2"):
        left = _freeze_kernel_like(k.k1)
        right = _freeze_kernel_like(k.k2)
        if k.__class__.__name__.lower() == "sum":
            return left + right
        else:
            return left * right
    if isinstance(k, RBF):
        return RBF(length_scale=np.array(k.length_scale, float), length_scale_bounds="fixed")
    if isinstance(k, Matern):
        return Matern(length_scale=np.array(k.length_scale, float),
                      length_scale_bounds="fixed", nu=k.nu)
    if isinstance(k, ConstantKernel):
        return ConstantKernel(constant_value=float(k.constant_value), constant_value_bounds="fixed")
    if isinstance(k, WhiteKernel):
        return WhiteKernel(noise_level=float(k.noise_level), noise_level_bounds="fixed")
    return k


def pick_spatial_model_for_layer(XY, Z, verbose=True):
    """
    Automated spatial model selection (angle + kernel) via CV-NLL, deterministic.

    Returns:
        angle_deg (float): chosen anisotropy azimuth (deg, 0..180)
        kernel_name (str): one of {'rbf','matern05','matern15','matern25'}
        kernel_obj (sklearn kernel): base kernel object with broad bounds (will be fit later)
    """
    XY = np.asarray(XY, float)
    Z = np.asarray(Z, float)
    if XY.shape[0] < 3:
        if verbose:
            print("[SPAT] too few points -> fallback RBF, angle=0 deg")
        return 0.0, "rbf", _make_kernel("rbf", GP_NOISE_LEVEL)

    # principal directions (stable) as seeds
    try:
        C = np.cov(XY.T)
        eigvals, eigvecs = np.linalg.eigh(C)
        az0 = math.degrees(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))
        base_angles = [az0, (az0 + 90.0) % 180.0]
    except Exception:
        base_angles = [0.0, 90.0]

    # expand deterministically around principals
    angle_candidates = sorted({
        round(a % 180.0, 1)
        for A in base_angles
        for a in (A - 30, A - 15, A, A + 15, A + 30, (A + 90), (A + 90 - 15), (A + 90 + 15))
    } | {0.0, 90.0})

    best_score = float("inf")
    best_angle, best_kname, best_kernel = None, None, None

    for ang in angle_candidates:
        for kname in SPATIAL_KERNELS:
            score = _cv_score_for_kernel_angle(
                XY, Z, kname, ang,
                n_restarts=SPATIAL_MAX_RESTARTS,
                folds=SPATIAL_CV_FOLDS,
                random_state=SEED
            )
            if score < best_score:
                best_score = score
                best_angle = float(ang)
                best_kname = kname
                best_kernel = _make_kernel(kname, GP_NOISE_LEVEL)

    if verbose:
        print(f"[SPAT] Angles tried: {len(angle_candidates)} | Best angle={best_angle:.1f} deg, kernel={best_kname} | CV-NLL={best_score:.4f}")

    return best_angle, best_kname, best_kernel


# =============================================================================
# Fit GP models
# =============================================================================
def fit_gp_models(layer_latents, n_restarts):
    """
    Fit a GP per latent dimension with the automatically selected angle+kernel.
    Returns:
        gp_models: dict layer -> {
            "angle": float,
            "gps": [GaussianProcessRegressor,...],
            "meta": {               # NEW: reproducibility payload
                "kernel_name": str,
                "angle_deg": float,
                "cv_folds": int,
                "n_restarts": int,
                "shared_hypers": bool,
                "final_kernel_repr": str,
                "final_kernel_params": dict
            }
        }
    """
    def _kernel_to_dict(k):
        # Lightweight, robust serialization of a possibly composite kernel
        def _is_comp(x, name):
            return x.__class__.__name__.lower() == name
        if hasattr(k, "k1") and hasattr(k, "k2"):
            op = "sum" if _is_comp(k, "Sum") else ("product" if _is_comp(k, "Product") else "composite")
            return {"op": op, "left": _kernel_to_dict(k.k1), "right": _kernel_to_dict(k.k2)}
        if isinstance(k, RBF):
            return {"type": "RBF", "length_scale": np.asarray(k.length_scale, float).tolist()}
        if isinstance(k, Matern):
            return {"type": f"Matern(nu={k.nu})", "length_scale": np.asarray(k.length_scale, float).tolist()}
        if isinstance(k, ConstantKernel):
            return {"type": "Constant", "value": float(k.constant_value)}
        if isinstance(k, WhiteKernel):
            return {"type": "White", "noise_level": float(k.noise_level)}
        # fallback
        try:
            return {"type": k.__class__.__name__, **{kk: (float(v) if np.isscalar(v) else str(v)) for kk, v in k.get_params().items()}}
        except Exception:
            return {"type": k.__class__.__name__, "repr": str(k)}

    gp_models = {}
    for l, pack in layer_latents.items():
        Z, XY = pack
        if Z.shape[0] < 2:
            if DEBUG:
                print(f"[LAYER {l}] Too few latents for GP; using noise prior.")
            gp_models[l] = {"angle": 0.0, "gps": [], "meta": {
                "kernel_name": "none",
                "angle_deg": 0.0,
                "cv_folds": SPATIAL_CV_FOLDS,
                "n_restarts": 0,
                "shared_hypers": False,
                "final_kernel_repr": "none",
                "final_kernel_params": {}
            }}
            continue

        angle_deg, kernel_name, kernel_obj = pick_spatial_model_for_layer(XY, Z, verbose=DEBUG)
        XY_rot = _rotate_2d(XY, angle_deg)

        gps = []
        shared_kernel_fixed = None
        for j in range(Z.shape[1]):
            if j == 0 or not SPATIAL_SHARE_HYPERS_ACROSS_DIMS:
                gp = GaussianProcessRegressor(
                    kernel=kernel_obj,
                    normalize_y=True,
                    n_restarts_optimizer=n_restarts,
                    random_state=SEED + j
                )
                gp.fit(XY_rot, Z[:, j])
                if j == 0 and SPATIAL_SHARE_HYPERS_ACROSS_DIMS:
                    shared_kernel_fixed = _freeze_kernel_like(gp.kernel_)
            else:
                gp = GaussianProcessRegressor(
                    kernel=shared_kernel_fixed,
                    normalize_y=True,
                    n_restarts_optimizer=0,
                    random_state=SEED + j
                )
                gp.fit(XY_rot, Z[:, j])
            gps.append(gp)

        # reproducibility payload taken from first dim
        krepr = str(gps[0].kernel_) if gps else "none"
        kdict = _kernel_to_dict(gps[0].kernel_) if gps else {}
        gp_models[l] = {
            "angle": angle_deg,
            "gps": gps,
            "meta": {
                "kernel_name": kernel_name,
                "angle_deg": float(angle_deg),
                "cv_folds": int(SPATIAL_CV_FOLDS),
                "n_restarts": int(n_restarts),
                "shared_hypers": bool(SPATIAL_SHARE_HYPERS_ACROSS_DIMS),
                "final_kernel_repr": krepr,
                "final_kernel_params": kdict
            }
        }

        if DEBUG and gps:
            print(f"[LAYER {l}] GP fitted: dims={len(gps)}  angle={angle_deg:.1f} deg  kernel={krepr}")
    return gp_models


# =============================================================================
# Grid / query points
# =============================================================================
def build_query_grid(meta, mode="hull"):
    xs = []
    ys = []
    for cid, rec in meta.items():
        x, y = rec.get("x", None), rec.get("y", None)
        if (x is None) or (y is None) or not np.isfinite(x) or not np.isfinite(y):
            continue
        xs.append(float(x))
        ys.append(float(y))
    xs, ys = np.array(xs), np.array(ys)
    if xs.size == 0 or ys.size == 0:
        raise SystemExit("No valid CPT coordinates in meta.")
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    gx = np.arange(xmin, xmax + VOXEL_DX * 0.5, VOXEL_DX)
    gy = np.arange(ymin, ymax + VOXEL_DY * 0.5, VOXEL_DY)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    if mode.lower() == "hull":
        hull = convex_hull(np.column_stack([xs, ys]))
        mask = points_in_polygon_mask(XX, YY, hull)
        grid_xy = np.column_stack([XX[mask], YY[mask]])
    else:
        grid_xy = np.column_stack([XX.ravel(), YY.ravel()])
        mask = np.ones_like(XX, bool)
        hull = None
    cpt_xy = np.column_stack([xs, ys])
    all_xy = np.vstack([grid_xy, cpt_xy])
    all_xy = np.unique(np.round(all_xy, 6), axis=0)
    grid_ixiy = np.argwhere(mask)
    info = {"gx": gx, "gy": gy, "mask": mask, "grid_ixiy": grid_ixiy, "hull": hull, "cpt_xy": cpt_xy}
    return all_xy, info


# =============================================================================
# Surface interpolation (TOP/BOTTOM per layer)
# =============================================================================
def build_surfaces(meta, interfaces, num_layers, X_query):
    def _interp_surface(samples_xy, samples_z, Xq):
        samples_xy = np.asarray(samples_xy, float)
        samples_z = np.asarray(samples_z, float)
        if samples_xy.shape[0] == 0:
            return np.full(Xq.shape[0], np.nan, float)
        z_lin = None
        if samples_xy.shape[0] >= 3:
            z_lin = griddata(samples_xy, samples_z, Xq, method="linear")
        z_near = griddata(samples_xy, samples_z, Xq, method="nearest")
        if z_lin is None:
            return z_near.astype(float)
        out = z_lin.astype(float)
        mask = ~np.isfinite(out)
        out[mask] = z_near[mask]
        return out

    top_surf = {}
    bot_surf = {}
    for l in range(1, num_layers + 1):
        top_xy, top_z = [], []
        bot_xy, bot_z = [], []
        for rec in meta.values():
            x, y = rec.get("x"), rec.get("y")
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if l == 1:
                zt = rec.get("z_top")
            else:
                name_top = interfaces[l - 2] if (l - 2) < len(interfaces) else None
                zt = rec["interfaces"].get(name_top) if name_top is not None else None
            if l < num_layers:
                name_bot = interfaces[l - 1] if (l - 1) < len(interfaces) else None
                zb = rec["interfaces"].get(name_bot) if name_bot is not None else None
            else:
                zb = rec.get("z_bot")
            if zt is not None and np.isfinite(zt):
                top_xy.append([x, y])
                top_z.append(float(zt))
            if zb is not None and np.isfinite(zb):
                bot_xy.append([x, y])
                bot_z.append(float(zb))
        t_arr = _interp_surface(top_xy, top_z, X_query)
        b_arr = _interp_surface(bot_xy, bot_z, X_query)
        # enforce ordering if any crossing (tiny epsilon separation)
        bad = np.isfinite(t_arr) & np.isfinite(b_arr) & (b_arr >= t_arr - 1e-9)
        if np.any(bad):
            mid = 0.5 * (t_arr[bad] + b_arr[bad])
            t_arr[bad] = mid + 5e-10
            b_arr[bad] = mid - 5e-10
        top_surf[l] = t_arr
        bot_surf[l] = b_arr
    return top_surf, bot_surf


# =============================================================================
# Posterior precompute for speed
# =============================================================================
def _robust_cholesky(Sigma):
    """Robust Cholesky with jitter escalation."""
    jitter = 1e-9 * float(np.mean(np.diag(Sigma)) + 1.0)
    for _ in range(6):  # escalate jitter up to ~1e-4 scale
        try:
            S = Sigma.copy()
            idx = np.diag_indices_from(S)
            S[idx] += jitter
            L = np.linalg.cholesky(S).astype(np.float32)
            return L
        except np.linalg.LinAlgError:
            jitter *= 10.0
    # last resort: eigen clamp
    w, V = np.linalg.eigh(Sigma)
    w = np.clip(w, 1e-8, None)
    S = (V * w).dot(V.T).astype(np.float32)
    return np.linalg.cholesky(S)


def _precompute_posterior_for_layer(pack, coords):
    gps = pack["gps"]
    if len(gps) == 0:
        return None
    gp0 = gps[0]
    kernel = gp0.kernel_
    Xtr = gp0.X_train_
    Ltr = gp0.L_
    angle = pack["angle"]
    Xte_rot = _rotate_2d(coords, angle)
    K_trans = kernel(Xte_rot, Xtr)
    v = solve_triangular(Ltr, K_trans.T, lower=True, check_finite=False)
    Kss = kernel(Xte_rot, Xte_rot)
    Sigma = Kss - v.T.dot(v)
    L = _robust_cholesky(Sigma)
    M, D = Xte_rot.shape[0], len(gps)
    MU = np.empty((M, D), dtype=np.float32)
    for j, gp in enumerate(gps):
        MU[:, j] = gp.predict(Xte_rot).astype(np.float32)
    return {"L": L, "MU": MU}


def build_posterior_caches(gp_models, X_query, layer_valid_idx):
    for l, pack in gp_models.items():
        idx = layer_valid_idx.get(l, None)
        if idx is None or len(idx) == 0 or len(pack["gps"]) == 0:
            gp_models[l]["cache"] = None
            continue
        coords = X_query[idx]
        cache = _precompute_posterior_for_layer(pack, coords)
        gp_models[l]["cache"] = cache
        if DEBUG and cache is not None:
            L = cache["L"]
            MU = cache["MU"]
            print(f"[LAYER {l}] Posterior cache: L {L.shape}, MU {MU.shape}")


# =============================================================================
# Sample one realization latent fields
# =============================================================================
def sample_latent_map(layer, gp_models, coords, latent_dim):
    pack = gp_models.get(layer, None)
    if pack is None or len(pack.get("gps", [])) != latent_dim:
        Z = np.random.randn(coords.shape[0], latent_dim).astype(np.float32)
        return Z
    cache = pack.get("cache", None)
    if cache is not None:
        L = cache["L"]
        MU = cache["MU"]
        E = np.random.randn(MU.shape[0], latent_dim).astype(np.float32)
        Z = MU + L.dot(E)
        return Z
    angle = pack["angle"]
    coords_rot = _rotate_2d(coords, angle)
    Z = np.zeros((coords_rot.shape[0], latent_dim), float)
    for j, gp in enumerate(pack["gps"]):
        y = gp.sample_y(coords_rot, n_samples=1, random_state=np.random.RandomState(np.random.randint(0, 1_000_000)))
        Z[:, j] = y.ravel()
    return Z.astype(np.float32)


def decode_profiles(model, latents):
    with torch.no_grad():
        zt = torch.tensor(latents, dtype=torch.float32, device=device)
        out = model.decode(zt).cpu().numpy()
    return out  # NS space (Gaussian)


# =============================================================================
# Auto-tune (NS space)
# =============================================================================
def quick_score(meta, interfaces, num_layers, cpt_map, candidate, hull_poly, inner_margin, epochs_tune=60):
    n_points = candidate["LAYER_PROFILE_POINTS"]
    latent_dim = candidate["LATENT_DIM"]
    hidden = candidate["VAE_HIDDEN"]
    klw = candidate["KL_WEIGHT"]
    gp_noise = candidate["GP_NOISE_LEVEL"]

    Xns, Xraw, XYs, NSs, _ = build_layer_datasets(meta, interfaces, num_layers, cpt_map, n_points)

    total_loss = []
    rng = np.random.RandomState(SEED + 13)
    for l in range(1, num_layers + 1):
        X = Xns[l]
        XY = XYs[l]
        if X.shape[0] < 3:
            continue
        # random 20% holdout for scoring (independent of inner-only VAE val inside training)
        idx = rng.permutation(X.shape[0])
        n_hold = max(1, int(0.2 * X.shape[0]))
        hold_idx = idx[:n_hold]
        tr_idx = idx[n_hold:]
        Xtr, XYtr = X[tr_idx], XY[tr_idx]
        Xho, XYho = X[hold_idx], XY[hold_idx]

        vae = train_vaes({l: Xtr}, {l: XYtr}, n_points, latent_dim, hidden, LEARNING_RATE,
                         epochs_tune, klw, patience=max(5, EARLY_STOP_PATIENCE // 3),
                         hull_poly=hull_poly, inner_margin=inner_margin)
        if l not in vae:
            continue
        model = vae[l]
        with torch.no_grad():
            mu, _ = model.encode(torch.tensor(Xtr, dtype=torch.float32, device=device))
            Ztr = mu.cpu().numpy()

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4), nu=1.5) \
                 + WhiteKernel(noise_level=gp_noise, noise_level_bounds=(1e-8, 1e-1))
        gps = []
        for j in range(latent_dim):
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          n_restarts_optimizer=2, random_state=SEED + j)
            gp.fit(XYtr, Ztr[:, j])
            gps.append(gp)
        Zho = np.column_stack([gp.predict(XYho) for gp in gps])
        dec_ns = decode_profiles(model, Zho)
        mse = float(np.mean((dec_ns - Xho) ** 2))
        total_loss.append(mse)
    if not total_loss:
        return 1e6
    return float(np.mean(total_loss))


def _grid_candidates():
    # broadened grid + a couple higher-capacity options; all remain modest
    grid = [
        {"LAYER_PROFILE_POINTS": 96, "LATENT_DIM": 6, "VAE_HIDDEN": 192, "KL_WEIGHT": 0.06, "GP_NOISE_LEVEL": 1e-4},
        {"LAYER_PROFILE_POINTS": 128, "LATENT_DIM": 8, "VAE_HIDDEN": 256, "KL_WEIGHT": 0.10, "GP_NOISE_LEVEL": 1e-4},
        {"LAYER_PROFILE_POINTS": 128, "LATENT_DIM": 10, "VAE_HIDDEN": 256, "KL_WEIGHT": 0.08, "GP_NOISE_LEVEL": 3e-4},
        {"LAYER_PROFILE_POINTS": 160, "LATENT_DIM": 10, "VAE_HIDDEN": 256, "KL_WEIGHT": 0.06, "GP_NOISE_LEVEL": 3e-4},
        {"LAYER_PROFILE_POINTS": 160, "LATENT_DIM": 12, "VAE_HIDDEN": 320, "KL_WEIGHT": 0.10, "GP_NOISE_LEVEL": 3e-4},
        {"LAYER_PROFILE_POINTS": 192, "LATENT_DIM": 12, "VAE_HIDDEN": 320, "KL_WEIGHT": 0.12, "GP_NOISE_LEVEL": 1e-3},
    ]
    return grid


def _local_random_around(best, n=4, rng=None):
    if best is None:
        return []
    rng = np.random.RandomState(SEED + 902) if rng is None else rng
    outs = []
    for _ in range(n):
        cand = dict(best)
        cand["LAYER_PROFILE_POINTS"] = int(np.clip(cand["LAYER_PROFILE_POINTS"] + rng.randint(-16, 17), 80, 224))
        cand["LATENT_DIM"] = int(np.clip(cand["LATENT_DIM"] + rng.randint(-2, 3), 4, 16))
        cand["VAE_HIDDEN"] = int(np.clip(cand["VAE_HIDDEN"] + rng.randint(-64, 65), 128, 512))
        cand["KL_WEIGHT"] = float(np.clip(cand["KL_WEIGHT"] * (1.0 + rng.uniform(-0.3, 0.3)), 0.03, 0.25))
        cand["GP_NOISE_LEVEL"] = float(np.clip(cand["GP_NOISE_LEVEL"] * (1.0 + rng.uniform(-0.7, 0.7)), 1e-5, 2e-3))
        outs.append(cand)
    return outs


def autotune(meta, interfaces, num_layers, cpt_map, hull_poly, inner_margin, out_dir=None):
    print("[AUTO-TUNE] Quick parameter search...")
    base = _grid_candidates()
    tried = []
    best, best_score = None, float("inf")
    for i, C in enumerate(base, 1):
        s = quick_score(meta, interfaces, num_layers, cpt_map, C, hull_poly, inner_margin, epochs_tune=60)
        print(f"[AUTO-TUNE] Grid {i}/{len(base)} -> score={s:.6f} | {C}")
        tried.append((C, s))
        if s < best_score:
            best_score, best = s, C
    # small local random search around current best
    local = _local_random_around(best, n=4)
    for i, C in enumerate(local, 1):
        s = quick_score(meta, interfaces, num_layers, cpt_map, C, hull_poly, inner_margin, epochs_tune=50)
        print(f"[AUTO-TUNE] Local {i}/{len(local)} -> score={s:.6f} | {C}")
        tried.append((C, s))
        if s < best_score:
            best_score, best = s, C
    print(f"[AUTO-TUNE] Best: score={best_score:.6f} | {best}")
    if SAVE_AUTOTUNE_JSON and out_dir:
        ensure_dir(out_dir)
        path = os.path.join(out_dir, "autotune_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "best_score": best_score,
                "best": best,
                "tried": [{"score": s, **c} for (c, s) in tried]
            }, f, indent=2)
        print(f"[AUTO-TUNE] Saved results -> {path}")
    return best


# =============================================================================
# Residual kriging (robust + depth-window)
# =============================================================================
def _winsorize(arr, lo_q, hi_q):
    lo = np.nanpercentile(arr, lo_q * 100.0)
    hi = np.nanpercentile(arr, hi_q * 100.0)
    return np.clip(arr, lo, hi)


def align_mean_with_cpt_residuals(mean_prof_l, X_query_l, layer_cpt_ids, layer_coords_all,
                                  layer_profiles_raw_all, coord_to_row, depth_rel,
                                  gp_noise=1e-6, depth_samples=32):
    """
    Robust residual alignment:
     - smooth residuals in a depth window (RESID_SMOOTH_WINDOW)
     - winsorize residuals before kriging (RESID_WINSOR_QUANTILES)
    """
    P = mean_prof_l.shape[1]
    if depth_samples >= P:
        depth_idx = np.arange(P, dtype=int)
    else:
        depth_idx = np.linspace(0, P - 1, depth_samples).astype(int)

    w = max(1, int(RESID_SMOOTH_WINDOW))
    if w % 2 == 0:
        w += 1
    rhalf = w // 2

    for j in depth_idx:
        train_xy = []
        train_r = []
        j0_lo = max(0, j - rhalf)
        j0_hi = min(P - 1, j + rhalf)
        for cid, (x, y), prof_raw in zip(layer_cpt_ids, layer_coords_all, layer_profiles_raw_all):
            key = (round(float(x), 6), round(float(y), 6))
            row = coord_to_row.get(key, None)
            if row is None:
                continue
            r_segment = prof_raw[j0_lo:j0_hi + 1] - mean_prof_l[row, j0_lo:j0_hi + 1]
            if r_segment.size == 0 or not np.isfinite(r_segment).any():
                continue
            r_val = float(np.nanmean(r_segment))
            if np.isfinite(r_val):
                train_xy.append([x, y])
                train_r.append(r_val)
        if len(train_xy) < 2:
            continue

        train_xy = np.array(train_xy, float)
        train_r = np.array(train_r, float)
        if RESID_WINSOR_QUANTILES is not None and len(train_r) > 4:
            lo_q, hi_q = RESID_WINSOR_QUANTILES
            train_r = _winsorize(train_r, lo_q, hi_q)

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=[30.0, 30.0], length_scale_bounds=(1e-1, 1e4)) \
                 + WhiteKernel(noise_level=gp_noise, noise_level_bounds=(1e-9, 1e-3))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=3, random_state=SEED + 123)
        gp.fit(train_xy, train_r)
        res_pred = gp.predict(X_query_l)
        for jj in range(j0_lo, j0_hi + 1):
            mean_prof_l[:, jj] += res_pred
    return mean_prof_l


def _aggregate_r2_over_depth(resid_vec, agg="mean"):
    rv = np.asarray(resid_vec, float)
    rv = rv[np.isfinite(rv)]
    if rv.size == 0:
        return np.nan
    r2 = rv ** 2
    # optional winsorize to reduce outlier influence
    if RESID_WINSOR_QUANTILES is not None and r2.size > 6:
        lo_q, hi_q = RESID_WINSOR_QUANTILES
        r2 = _winsorize(r2, lo_q, hi_q)
    if agg == "median":
        return float(np.median(r2))
    return float(np.mean(r2))


def build_residual_variance_map_and_alpha(mu_aligned, std_l, coords_valid,
                                          layer_cpt_ids, layer_coords_all, layer_profiles_raw_all,
                                          coord_to_row, profile_rel,
                                          mu_base_for_cv=None, oof_folds=5):
    """
    Cross-validated (out-of-fold) uncertainty calibration.

    Returns:
      - alpha: scalar >= 1.0 that rescales ensemble std (unit-normal calibration)
      - s2_map: GP-predicted residual variance over XY (added to ensemble variance)

    Notes:
      * OOF is done by repeatedly re-running the residual alignment using only the
        TRAIN fold CPTs, then measuring residuals on the VALID fold CPTs.
      * If mu_base_for_cv is None or there are too few CPTs, this falls back to the
        in-sample estimator (still clamps alpha >= 1.0).
    """
    # If nothing to calibrate...
    if mu_aligned.size == 0 or std_l.size == 0:
        return 1.0, np.zeros((coords_valid.shape[0],), dtype=np.float32)

    # Collect CPTs that exist on the grid
    rows = []
    for i, ((x, y), prof_raw) in enumerate(zip(layer_coords_all, layer_profiles_raw_all)):
        key = (round(float(x), 6), round(float(y), 6))
        r = coord_to_row.get(key, None)
        if r is not None:
            rows.append((i, r))
    if len(rows) < 3:
        # Too few CPTs -> conservative fallback (in-sample, alpha >= 1.0)
        num = 0.0
        den = 0.0
        train_xy = []
        train_s2 = []
        for (i, r) in rows:
            prof_raw = np.asarray(layer_profiles_raw_all[i], float)
            resid = prof_raw - np.asarray(mu_aligned[r, :], float)
            std_row = np.asarray(std_l[r, :], float)
            msk = np.isfinite(resid) & np.isfinite(std_row)
            if np.any(msk):
                num += float(np.sum(resid[msk] ** 2))
                den += float(np.sum(np.maximum(std_row[msk], 1e-12) ** 2))
            s2_i = _aggregate_r2_over_depth(resid, agg=RESIDUAL_VAR_AGG)
            if np.isfinite(s2_i):
                x, y = layer_coords_all[i]
                train_xy.append([x, y])
                train_s2.append(s2_i)

        alpha = 1.0 if den <= 0 else float(np.sqrt(num / den))
        alpha = float(np.clip(alpha, 1.0, 3.0))  # <-- clamp min=1.0

        if len(train_xy) < 2 or not ADD_RESIDUAL_VAR_MAP:
            return alpha, np.zeros((coords_valid.shape[0],), dtype=np.float32)

        train_xy = np.asarray(train_xy, float)
        train_s2 = np.asarray(train_s2, float)
        if RESID_WINSOR_QUANTILES is not None and train_s2.size > 6:
            lo_q, hi_q = RESID_WINSOR_QUANTILES
            train_s2 = _winsorize(train_s2, lo_q, hi_q)
        train_s2 = np.clip(train_s2, 0.0, None)

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=[30.0, 30.0],
                                                        length_scale_bounds=(1e-1, 1e4)) \
                 + WhiteKernel(noise_level=max(GP_NOISE_LEVEL, 1e-6),
                               noise_level_bounds=(1e-9, 1e-2))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=4, random_state=SEED + 4321)
        try:
            gp.fit(train_xy, train_s2)
            s2_pred = gp.predict(coords_valid)
        except Exception:
            s2_pred = np.full((coords_valid.shape[0],),
                              float(np.nanmean(train_s2) if train_s2.size else 0.0), float)

        s2_pred = np.clip(np.asarray(s2_pred, float), 0.0, None).astype(np.float32)
        return alpha, s2_pred

    # ===== OOF path =====
    # Need a "pre-alignment" mean to perform per-fold alignment with only TRAIN CPTs
    if mu_base_for_cv is None:
        # Best available proxy: remove in-sample bias by undoing nothing, but still OOF on s2
        mu_base_for_cv = mu_aligned.copy()

    from sklearn.model_selection import KFold
    k = max(2, min(int(oof_folds), len(rows)))
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED + 1357)

    # Fold accumulators
    num = 0.0
    den = 0.0
    oof_xy = []
    oof_s2 = []

    idx_all = np.arange(len(rows))
    for tr_idx, va_idx in kf.split(idx_all):
        # Training CPTs (lists sliced consistently)
        tr_ids = [layer_cpt_ids[rows[i][0]] for i in tr_idx]
        tr_coords = [layer_coords_all[rows[i][0]] for i in tr_idx]
        tr_profiles = [layer_profiles_raw_all[rows[i][0]] for i in tr_idx]

        # Start from the same baseline mean each fold
        mu_fold = np.asarray(mu_base_for_cv, float).copy()

        # Align using only TRAIN CPTs
        try:
            mu_fold = align_mean_with_cpt_residuals(
                mu_fold, coords_valid,
                tr_ids, tr_coords, tr_profiles,
                coord_to_row, profile_rel,
                gp_noise=1e-6,
                depth_samples=min(mu_fold.shape[1], max(8, ALIGN_DEPTH_SAMPLES))
            )
        except Exception:
            # If alignment fails, keep baseline mean
            pass

        # Validate on VALID CPTs
        for vi in va_idx:
            cpt_i, row_i = rows[vi]
            prof_raw = np.asarray(layer_profiles_raw_all[cpt_i], float)
            resid = prof_raw - np.asarray(mu_fold[row_i, :], float)

            std_row = np.asarray(std_l[row_i, :], float)
            msk = np.isfinite(resid) & np.isfinite(std_row)
            if np.any(msk):
                num += float(np.sum(resid[msk] ** 2))
                den += float(np.sum(np.maximum(std_row[msk], 1e-12) ** 2))

            s2_i = _aggregate_r2_over_depth(resid, agg=RESIDUAL_VAR_AGG)
            if np.isfinite(s2_i):
                x, y = layer_coords_all[cpt_i]
                oof_xy.append([x, y])
                oof_s2.append(s2_i)

    # OOF alpha (with conservative floor)
    if den <= 0.0 or not np.isfinite(num) or num <= 0.0:
        alpha = 1.0
    else:
        alpha = float(np.sqrt(num / den))
        alpha = float(np.clip(alpha, 1.0, 3.0))  # <-- clamp min=1.0

    # OOF s2 map
    if len(oof_xy) < 2 or not ADD_RESIDUAL_VAR_MAP:
        return alpha, np.zeros((coords_valid.shape[0],), dtype=np.float32)

    oof_xy = np.asarray(oof_xy, float)
    oof_s2 = np.asarray(oof_s2, float)

    if RESID_WINSOR_QUANTILES is not None and oof_s2.size > 6:
        lo_q, hi_q = RESID_WINSOR_QUANTILES
        oof_s2 = _winsorize(oof_s2, lo_q, hi_q)
    oof_s2 = np.clip(oof_s2, 0.0, None)

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=[30.0, 30.0],
                                                    length_scale_bounds=(1e-1, 1e4)) \
             + WhiteKernel(noise_level=max(GP_NOISE_LEVEL, 1e-6),
                           noise_level_bounds=(1e-9, 1e-2))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=4, random_state=SEED + 8642)
    try:
        gp.fit(oof_xy, oof_s2)
        s2_pred = gp.predict(coords_valid)
    except Exception:
        s2_pred = np.full((coords_valid.shape[0],),
                          float(np.nanmean(oof_s2) if oof_s2.size else 0.0), float)

    s2_pred = np.clip(np.asarray(s2_pred, float), 0.0, None).astype(np.float32)
    return alpha, s2_pred


# =============================================================================
# Helpers for prediction & validation
# =============================================================================
def _coord_index_map(coords_array):
    return {(round(float(x), 6), round(float(y), 6)): i for i, (x, y) in enumerate(coords_array)}


def _unpack_summary_profiles(summary):
    if len(summary) == 3:
        return summary
    mean_l, std_l = summary
    return mean_l, mean_l, std_l


def _predict_summary_ln_qc_at_xyz(x, y, z, layer_valid_idx, X_query, top_surf, bot_surf,
                                  adjusted_mean_prof, profile_rel):
    """
    Returns (mu, std) for the (x,y,z) point using adjusted mean/std profiles.
    Iterates over actually-available layers (dict keys) to avoid key/count mismatch.
    """
    key = (round(float(x), 6), round(float(y), 6))
    # iterate real layer ids present in adjusted_mean_prof
    for l in sorted(adjusted_mean_prof.keys()):
        idx = layer_valid_idx.get(l, None)
        if idx is None or len(idx) == 0:
            continue
        coords_l = X_query[idx]
        coord_to_row = _coord_index_map(coords_l)
        row = coord_to_row.get(key, None)
        if row is None:
            continue
        zt = top_surf[l][idx][row]
        zb = bot_surf[l][idx][row]
        if not (np.isfinite(zt) and np.isfinite(zb) and zb < zt):
            continue
        if (z <= zt + 1e-9) and (z >= zb - 1e-9):
            rel = (zt - z) / max(1e-12, (zt - zb))
            mu_l, median_l, std_l = _unpack_summary_profiles(adjusted_mean_prof[l])
            mu = float(np.interp(rel, profile_rel, mu_l[row]))
            median = float(np.interp(rel, profile_rel, median_l[row]))
            std = float(np.interp(rel, profile_rel, std_l[row]))
            return mu, median, max(std, 1e-9)
    return np.nan, np.nan, np.nan


def _predict_mu_std_ln_qc_at_xyz(x, y, z, layer_valid_idx, X_query, top_surf, bot_surf,
                                 adjusted_mean_prof, profile_rel):
    mu, _, std = _predict_summary_ln_qc_at_xyz(
        x, y, z, layer_valid_idx, X_query, top_surf, bot_surf,
        adjusted_mean_prof, profile_rel
    )
    return mu, std


def _validation_metrics(pairs, bands, stds=None):
    if len(pairs) == 0:
        out = {"N": 0, "MAE": np.nan, "RMSE": np.nan, "Bias": np.nan}
        for b in bands:
            out[f"Share_|err|<={b}"] = np.nan
        if stds is not None:
            for k in COVERAGE_SIGMAS:
                out[f"Coverage_±{k}σ"] = np.nan
        return out
    obs = np.array([p[0] for p in pairs], float)
    pred = np.array([p[1] for p in pairs], float)
    err = pred - obs
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    out = {"N": int(obs.size), "MAE": mae, "RMSE": rmse, "Bias": bias}
    for b in bands:
        share = float(np.mean(np.abs(err) <= b))
        out[f"Share_|err|<={b}"] = share
    if stds is not None and len(stds) == len(err):
        s = np.clip(np.asarray(stds, float), 1e-9, None)
        for k in COVERAGE_SIGMAS:
            cov = float(np.mean(np.abs(err) <= k * s))
            out[f"Coverage_±{k}σ"] = cov
    return out


def _write_validation_report(run_dir, round_id, holdout_ids, metrics_all, per_cpt_rows):
    run_dir = _resolve_path(run_dir)
    ensure_dir(run_dir)
    txt = os.path.join(run_dir, f"validation_summary_round_{round_id:02d}.txt")
    with open(txt, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"Validation round {round_id:02d}\n")
        f.write(f"Holdout CPTs: {', '.join(holdout_ids)}\n")
        for k, v in metrics_all.items():
            f.write(f"{k}: {v:.6f}" if isinstance(v, (float, np.floating)) else f"{k}: {v}")
            f.write("\n")
    if per_cpt_rows and isinstance(per_cpt_rows[0], dict):
        df = pd.DataFrame(per_cpt_rows)
        df.to_csv(os.path.join(run_dir, f"pairs_round_{round_id:02d}.csv"), index=False)
        return
    if per_cpt_rows and len(per_cpt_rows[0]) == 13:
        cols = [
            "cpt_id", "x", "y", "z", "layer_id", "Ic", "sbt_class",
            "ln_qc_obs", "ln_qc_pred", "ln_qc_pred_median", "pred_std",
            "abs_err", "abs_err_median"
        ]
    elif per_cpt_rows and len(per_cpt_rows[0]) == 11:
        cols = [
            "cpt_id", "x", "y", "z", "layer_id", "Ic", "sbt_class",
            "ln_qc_obs", "ln_qc_pred", "pred_std", "abs_err"
        ]
    else:
        cols = ["cpt_id", "x", "y", "z", "ln_qc_obs", "ln_qc_pred", "pred_std", "abs_err"]
    df = pd.DataFrame(per_cpt_rows, columns=cols)
    df.to_csv(os.path.join(run_dir, f"pairs_round_{round_id:02d}.csv"), index=False)


# =============================================================================
# One full pipeline run
# =============================================================================
def run_pipeline_and_outputs(meta_in, interfaces, num_layers, cpt_map_in, out_dir,
                             hull_poly_for_inner, inner_margin,
                             extra_eval_xy=None, jitter_surfaces=False, jitter_seed=None,
                             query_xy_override=None, write_outputs=True):
    # local import for timestamp without touching top-level imports
    from datetime import datetime

    out_dir = _resolve_path(out_dir)
    ensure_dir(out_dir)

    # ---------- DATASETS ----------
    layer_profiles_ns, layer_profiles_raw, layer_coords, layer_ns, layer_cpt_ids = \
        build_layer_datasets(meta_in, interfaces, num_layers, cpt_map_in, LAYER_PROFILE_POINTS)

    total_used = sum(v.shape[0] for v in layer_profiles_ns.values())
    if total_used == 0:
        raise SystemExit("No valid layer segments found (check meta/interfaces/columns).")

    # For manifest
    per_layer_counts = {int(l): int(layer_profiles_ns[l].shape[0]) for l in range(1, num_layers + 1)}

    # ---------- VAE ----------
    vae_models = train_vaes(layer_profiles_ns, layer_coords, LAYER_PROFILE_POINTS, LATENT_DIM,
                            VAE_HIDDEN, LEARNING_RATE, EPOCHS, KL_WEIGHT, EARLY_STOP_PATIENCE,
                            hull_poly=hull_poly_for_inner, inner_margin=inner_margin)

    layer_latents = encode_latents_per_layer(vae_models, layer_profiles_ns, layer_coords)

    # ---------- GP SELECTION + FIT ----------
    gp_models = fit_gp_models(layer_latents, GP_N_RESTARTS)

    # ---------- QUERY GRID ----------
    if query_xy_override is not None:
        X_query = np.asarray(query_xy_override, float).reshape(-1, 2)
        X_query = X_query[np.all(np.isfinite(X_query), axis=1)]
        X_query = np.unique(np.round(X_query, 6), axis=0)
        grid_info = {"mode": "query_xy_override", "nx": 0, "ny": 0, "count": int(X_query.shape[0])}
    else:
        X_query, grid_info = build_query_grid(meta_in, HULL_MODE)

    # Append explicitly requested evaluation XY points without dropping them.
    if extra_eval_xy is not None and len(extra_eval_xy) > 0:
        extra = np.asarray(extra_eval_xy, float).reshape(-1, 2)
        extra = extra[np.all(np.isfinite(extra), axis=1)]
        if extra.size > 0:
            X_query = np.vstack([X_query, extra])
            X_query = np.unique(np.round(X_query, 6), axis=0)

    top_surf, bot_surf = build_surfaces(meta_in, interfaces, num_layers, X_query)

    # Optional surface jitter (validation realism)
    if jitter_surfaces and SURFACE_JITTER_STD > 0:
        rng = np.random.RandomState(jitter_seed if jitter_seed is not None else SEED + 999)
        for l in range(1, num_layers + 1):
            t = top_surf[l].copy()
            b = bot_surf[l].copy()
            t += rng.normal(0.0, SURFACE_JITTER_STD, size=t.shape)
            b += rng.normal(0.0, SURFACE_JITTER_STD, size=b.shape)
            bad = b >= t - 1e-6
            if np.any(bad):
                mid = 0.5 * (t[bad] + b[bad])
                t[bad] = mid + 5e-7
                b[bad] = mid - 5e-7
            top_surf[l] = t
            bot_surf[l] = b

    # Valid XY indices per layer (cells where top/bot are valid and ordered)
    layer_valid_idx = {}
    for l in range(1, num_layers + 1):
        top = top_surf[l]
        bot = bot_surf[l]
        valid = np.where(np.isfinite(top) & np.isfinite(bot) & (bot < top - 1e-6))[0]
        layer_valid_idx[l] = valid
        if DEBUG:
            print(f"[LAYER {l}] Valid cells: {len(valid)}")

    profile_rel = np.linspace(0.0, 1.0, LAYER_PROFILE_POINTS)

    # Speed-ups for GP sampling
    build_posterior_caches(gp_models, X_query, layer_valid_idx)

    # Online mean/variance accumulators in ln(qc) space
    mean_prof = {}
    M2_prof = {}
    samples_prof = {}
    for l in range(1, num_layers + 1):
        m = len(layer_valid_idx[l])
        if m > 0:
            mean_prof[l] = np.zeros((m, LAYER_PROFILE_POINTS), np.float64)
            M2_prof[l] = np.zeros((m, LAYER_PROFILE_POINTS), np.float64)
            samples_prof[l] = []

    realizations_done = 0
    stable_iters = 0
    prev_avg_var = None
    prev_p95_var = None

    # ---------- ENSEMBLE ----------
    for sim in range(1, MAX_REALIZATIONS + 1):
        for l in range(1, num_layers + 1):
            if (l not in vae_models) or (len(layer_valid_idx[l]) == 0):
                continue
            idx = layer_valid_idx[l]
            coords = X_query[idx]
            Z = sample_latent_map(l, gp_models, coords, LATENT_DIM)
            dec_ns = decode_profiles(vae_models[l], Z)
            dec_ln = layer_ns[l].inverse(dec_ns)  # back to ln(qc)
            samples_prof[l].append(dec_ln.astype(np.float32, copy=False))
            if sim == 1:
                mean_prof[l][:] = dec_ln
            else:
                delta = dec_ln - mean_prof[l]
                mean_prof[l] += delta / sim
                M2_prof[l] += delta * (dec_ln - mean_prof[l])
        realizations_done = sim

        if sim >= max(2, MIN_REALIZATIONS):
            vars_flat = []
            for l in range(1, num_layers + 1):
                if l not in mean_prof:
                    continue
                var_l = M2_prof[l] / max(1, sim - 1)
                if var_l.size > 0:
                    vars_flat.append(var_l.ravel())
            if vars_flat:
                vf = np.concatenate(vars_flat)
                avg_var = float(np.nanmean(vf))
                p95_var = float(np.nanpercentile(vf, 95))
            else:
                avg_var = 0.0
                p95_var = 0.0

            rel_change_avg = abs(avg_var - (prev_avg_var if prev_avg_var is not None else avg_var)) / (
                prev_avg_var if (prev_avg_var not in (None, 0.0)) else 1.0)
            rel_change_p95 = abs(p95_var - (prev_p95_var if prev_p95_var is not None else p95_var)) / (
                prev_p95_var if (prev_p95_var not in (None, 0.0)) else 1.0)
            crit_met = (rel_change_avg < REL_TOL and rel_change_p95 < REL_TOL_STRICT) \
                       if STOP_MODE.lower() == "avg+p95" else (rel_change_avg < REL_TOL)

            prev_avg_var, prev_p95_var = avg_var, p95_var
            if crit_met:
                stable_iters += 1
            else:
                stable_iters = 0

            if DEBUG:
                print(f"[INFO] Realization {sim} | avg_var={avg_var:.6f}, p95_var={p95_var:.6f} | stable={stable_iters}")
            if stable_iters >= PATIENCE:
                print("Auto-stop: variability stabilized.")
                break

    median_prof = {}
    for l, samples in samples_prof.items():
        if samples:
            median_prof[l] = np.median(np.stack(samples, axis=0), axis=0).astype(np.float64)

    # ---------- Residual alignment + std calibration + heteroscedastic s2 map ----------
    print("Adjusting ensemble mean (robust residual kriging) + calibrating std + heteroscedastic map...")
    adjusted_mean_prof = {}
    calib_info = {}   # NEW: stash per-layer alpha & s2 stats for manifest

    for l in range(1, num_layers + 1):
        if l not in mean_prof or len(layer_valid_idx[l]) == 0:
            continue

        std_l = np.sqrt(M2_prof[l] / max(1, realizations_done - 1)) if realizations_done > 1 else np.zeros_like(mean_prof[l])
        mu_l = mean_prof[l].copy()
        median_l = median_prof.get(l, mean_prof[l]).copy()
        mu_before_align = mu_l.copy()

        coords_valid = X_query[layer_valid_idx[l]]
        coord_to_row = {(round(float(x), 6), round(float(y), 6)): r for r, (x, y) in enumerate(coords_valid)}

        # 1) align mean with robust residual kriging
        if ALIGN_MEAN_OK and len(layer_profiles_raw[l]) > 0 and len(layer_coords[l]) > 0:
            mu_l = align_mean_with_cpt_residuals(mu_l, coords_valid,
                                                 layer_cpt_ids[l], layer_coords[l],
                                                 layer_profiles_raw[l], coord_to_row,
                                                 profile_rel,
                                                 gp_noise=1e-6,
                                                 depth_samples=min(LAYER_PROFILE_POINTS, max(8, ALIGN_DEPTH_SAMPLES)))
        median_l = median_l + (mu_l - mu_before_align)

        # 2) per-layer alpha + XY s2 map (before hard conditioning)
        alpha, s2_map = 1.0, np.zeros((coords_valid.shape[0],), dtype=np.float32)
        if CALIBRATE_STD_ALPHA or ADD_RESIDUAL_VAR_MAP:
            alpha, s2_map = build_residual_variance_map_and_alpha(
                mu_l, std_l, coords_valid,
                layer_cpt_ids[l], layer_coords[l], layer_profiles_raw[l],
                coord_to_row, profile_rel
            )

        # 3) fuse: std_adj^2 = (alpha * std_l)^2 + s2_map
        std_adj = np.sqrt(np.maximum(0.0, (alpha * std_l) ** 2 + s2_map[:, None]))

        # 4) hard condition at training CPT XY rows
        if HARD_CONDITION_CPTS and len(layer_coords[l]) > 0:
            for (x, y), prof_raw in zip(layer_coords[l], layer_profiles_raw[l]):
                key = (round(float(x), 6), round(float(y), 6))
                row = coord_to_row.get(key, None)
                if row is not None:
                    mu_l[row, :] = prof_raw
                    median_l[row, :] = prof_raw
                    std_adj[row, :] = 0.0

        adjusted_mean_prof[l] = (mu_l, median_l, std_adj)

        # calibration stats for manifest
        calib_info[l] = {
            "alpha": float(alpha),
            "s2_min": float(np.min(s2_map) if s2_map.size else 0.0),
            "s2_median": float(np.median(s2_map) if s2_map.size else 0.0),
            "s2_max": float(np.max(s2_map) if s2_map.size else 0.0)
        }

        if DEBUG:
            print(f"[LAYER {l}] std-calibration alpha={alpha:.3f} | s2_map stats: "
                  f"min={calib_info[l]['s2_min']:.4g}, median={calib_info[l]['s2_median']:.4g}, max={calib_info[l]['s2_max']:.4g}")

    combined_rows = []
    combined_summary_rows = []
    comb_dual_xyz = None
    comb_summary_xyz = None
    if write_outputs:
        # ---------- Write outputs (per-layer + combined) ----------
        print("Writing output .xyz and .ply files...")
        for l in range(1, num_layers + 1):
            if l not in adjusted_mean_prof:
                continue
            idx = layer_valid_idx[l]
            if len(idx) == 0:
                continue
            coords = X_query[idx]
            top = top_surf[l][idx]
            bot = bot_surf[l][idx]
            mean_l, median_l, std_l = _unpack_summary_profiles(adjusted_mean_prof[l])

            layer_rows = []
            layer_summary_rows = []
            for i in range(coords.shape[0]):
                zt, zb = top[i], bot[i]
                thick = zt - zb
                if not (np.isfinite(zt) and np.isfinite(zb) and thick > 0):
                    continue
                nsteps = max(1, int(math.ceil(thick / VOXEL_DZ)))
                z_line = np.linspace(zt, zb, nsteps)
                rel = (zt - z_line) / (thick + 1e-12)

                vals_m = np.interp(rel, profile_rel, mean_l[i])
                vals_med = np.interp(rel, profile_rel, median_l[i])
                vals_s = np.interp(rel, profile_rel, std_l[i])

                x, y = coords[i, 0], coords[i, 1]
                layer_rows += [(x, y, float(z), float(mv), float(sv)) for z, mv, sv in zip(z_line, vals_m, vals_s)]
                layer_summary_rows += [
                    (x, y, float(z), float(mv), float(medv), float(sv))
                    for z, mv, medv, sv in zip(z_line, vals_m, vals_med, vals_s)
                ]

            layer_dual_xyz = os.path.join(out_dir, f"mean_std_layer{l}.xyz")
            write_xyz_dual(layer_dual_xyz, layer_rows, names=("ln_qc_mean", "ln_qc_std"))
            layer_summary_xyz = os.path.join(out_dir, f"mean_median_std_layer{l}.xyz")
            write_xyz_summary(layer_summary_xyz, layer_summary_rows)
            if PLY_VOXEL_MESH:
                layer_dual_mesh = os.path.join(out_dir, f"mean_std_layer{l}_voxels.ply")
                write_ply_voxel_mesh_dual(layer_dual_mesh, layer_rows, VOXEL_DX, VOXEL_DY, VOXEL_DZ,
                                          names=("ln_qc_mean", "ln_qc_std"), color_by=PLY_COLOR_BY)
            print(f"Layer {l}: written XYZ and voxel PLY.")
            combined_rows.extend(layer_rows)
            combined_summary_rows.extend(layer_summary_rows)

        comb_dual_xyz = os.path.join(out_dir, "mean_std_combined.xyz")
        write_xyz_dual(comb_dual_xyz, combined_rows, names=("ln_qc_mean", "ln_qc_std"))
        comb_summary_xyz = os.path.join(out_dir, "mean_median_std_combined.xyz")
        write_xyz_summary(comb_summary_xyz, combined_summary_rows)
        if PLY_VOXEL_MESH:
            comb_dual_mesh = os.path.join(out_dir, "mean_std_combined_voxels.ply")
            write_ply_voxel_mesh_dual(comb_dual_mesh, combined_rows, VOXEL_DX, VOXEL_DY, VOXEL_DZ,
                                      names=("ln_qc_mean", "ln_qc_std"), color_by=PLY_COLOR_BY)
        print("Combined outputs saved.")
    else:
        print("Skipping grid export for prediction-only validation run.")

    # ---------- Manifest (reproducibility) ----------
    # Gather per-layer GP meta
    gp_meta = {int(l): gp_models[l].get("meta", {}) for l in gp_models.keys()}

    manifest = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "device": str(device),
        "config": {
            "LAYER_PROFILE_POINTS": int(LAYER_PROFILE_POINTS),
            "LATENT_DIM": int(LATENT_DIM),
            "VAE_HIDDEN": int(VAE_HIDDEN),
            "EPOCHS": int(EPOCHS),
            "BATCH_SIZE": int(BATCH_SIZE),
            "LEARNING_RATE": float(LEARNING_RATE),
            "KL_WEIGHT": float(KL_WEIGHT),
            "KL_ANNEAL_START": float(KL_ANNEAL_START),
            "KL_ANNEAL_EPOCHS": int(KL_ANNEAL_EPOCHS),
            "DROPOUT_P": float(DROPOUT_P),
            "WEIGHT_DECAY": float(WEIGHT_DECAY),
            "CLIP_GRAD_NORM": float(CLIP_GRAD_NORM) if CLIP_GRAD_NORM else 0.0,
            "USE_AMP": bool(USE_AMP),
            "LR_SCHEDULER": str(LR_SCHEDULER),
            "SPATIAL_KERNELS": list(SPATIAL_KERNELS),
            "SPATIAL_CV_FOLDS": int(SPATIAL_CV_FOLDS),
            "SPATIAL_MAX_RESTARTS": int(SPATIAL_MAX_RESTARTS),
            "SPATIAL_SHARE_HYPERS_ACROSS_DIMS": bool(SPATIAL_SHARE_HYPERS_ACROSS_DIMS),
            "NS_WINSOR_QUANTILES": list(NS_WINSOR_QUANTILES) if NS_WINSOR_QUANTILES else None,
            "RESID_SMOOTH_WINDOW": int(RESID_SMOOTH_WINDOW),
            "RESID_WINSOR_QUANTILES": list(RESID_WINSOR_QUANTILES) if RESID_WINSOR_QUANTILES else None,
            "CALIBRATE_STD_ALPHA": bool(CALIBRATE_STD_ALPHA),
            "ADD_RESIDUAL_VAR_MAP": bool(ADD_RESIDUAL_VAR_MAP),
            "RESIDUAL_VAR_AGG": str(RESIDUAL_VAR_AGG),
            "VOXEL_DX": float(VOXEL_DX),
            "VOXEL_DY": float(VOXEL_DY),
            "VOXEL_DZ": float(VOXEL_DZ),
            "HULL_MODE": str(HULL_MODE),
            "HULL_INNER_MARGIN": float(HULL_INNER_MARGIN),
            "SEED": int(SEED)
        },
        "data_summary": {
            "num_cpts_meta": int(sum(1 for _ in meta_in.keys())),
            "layers": per_layer_counts,
            "query_points": int(X_query.shape[0])
        },
        "gp_selection": gp_meta,
        "calibration": {int(k): v for k, v in calib_info.items()},
        "ensemble": {
            "realizations_done": int(realizations_done),
            "stop_mode": str(STOP_MODE),
            "rel_tol": float(REL_TOL),
            "rel_tol_strict": float(REL_TOL_STRICT),
            "min_realizations": int(MIN_REALIZATIONS),
            "max_realizations": int(MAX_REALIZATIONS)
        },
        "outputs": {
            "combined_xyz": _resolve_path(comb_dual_xyz) if comb_dual_xyz else None,
            "combined_summary_xyz": _resolve_path(comb_summary_xyz) if comb_summary_xyz else None,
            "dir": _resolve_path(out_dir)
        }
    }
    _save_run_manifest(out_dir, manifest)

    # ---------- Return ----------
    result = {
        "X_query": X_query,
        "top_surf": top_surf,
        "bot_surf": bot_surf,
        "layer_valid_idx": layer_valid_idx,
        "adjusted_mean_prof": adjusted_mean_prof,
        "profile_rel": profile_rel,
        "realizations_done": realizations_done,
        "combined_xyz_path": _resolve_path(comb_dual_xyz) if comb_dual_xyz else None,
        "combined_summary_xyz_path": _resolve_path(comb_summary_xyz) if comb_summary_xyz else None
    }
    return result


# =============================================================================
# Helper
# =============================================================================
def _save_run_manifest(out_dir, manifest_obj, fname="run_manifest.json"):
    try:
        out_dir = _resolve_path(out_dir)
        ensure_dir(out_dir)
        path = os.path.join(out_dir, fname)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest_obj, f, indent=2)
        if DEBUG:
            print(f"[MANIFEST] Saved -> {path}")
    except Exception as e:
        print(f"[MANIFEST] WARN: could not save manifest: {e}")
