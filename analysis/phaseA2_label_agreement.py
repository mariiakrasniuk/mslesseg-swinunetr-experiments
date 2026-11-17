"""Phase A2: do wavelet-defined lesion labels differ from Shang et al.'s labels?

Training masks only (P1-P40, all timepoints). Lesions = 26-connected components >= 3 voxels
(same as evaluate_lesions.py). Voxels are 1 mm isotropic, so voxels = mm^3.

SIZE
  MSL [Shang et al.]: volume < 40 small, 40-103 medium, >= 103 large.
  Wavelet scale: undecimated Haar low-pass at level j is a 2^j-voxel moving average (per axis).
  A lesion "survives" level j if, computed on the lesion alone, some voxel of that low-pass
  band is >= 0.5 (the lesion fills at least half of some 2^j cube). Scale = last surviving
  level: <= 1 small, 2 medium, >= 3 large.  Also: a proportion-matched version (same class
  counts as MSL, ranked by a continuous width score) to separate shape from threshold choice.

BOUNDARY (voxel level, lesion voxels only)
  DBL [Shang et al.]: Euclidean distance to the nearest background voxel <= 1 mm -> boundary.
  Wavelet: undecimated Haar detail bands of the mask. A lesion voxel is 'edge' if a non-zero
  level-1 detail coefficient covers it, 'near-edge' if only level <= 2 ones do, else interior.
  Computed exactly with pywt.swtn (a chessboard-distance shortcut matches level 1 exactly but
  level 2 only ~97%, because some 3-D level-2 detail coefficients cancel).
"""
import glob, os, re
from multiprocessing import Pool
import numpy as np
import pandas as pd
import nibabel as nib
import pywt
from scipy import ndimage

MIN_SIZE = 3
STRUCT26 = np.ones((3, 3, 3), bool)


def wavelet_scale(comp):
    """comp: bool crop with padding. Returns (scale level 0..4, continuous width score)."""
    x = comp.astype(np.float32)
    surv = [True]                               # level 0: the lesion itself
    fills = []
    for j in range(1, 5):
        w = 2 ** j
        f = ndimage.uniform_filter(x, size=w, mode="constant").max()
        fills.append(f)
        surv.append(f >= 0.5 - 1e-6)
    level = max(j for j in range(5) if all(surv[: j + 1]))
    # continuous score: level + fill fraction at the next level (tie-break inside a level)
    score = level + (fills[level] if level < 4 else 1.0)
    return level, score


def chessboard_shell(lesion, radius):
    """Lesion voxels with background within chessboard distance <= radius."""
    if radius <= 0:
        return np.zeros_like(lesion)
    eroded = ndimage.binary_erosion(lesion, structure=STRUCT26, iterations=radius, border_value=0)
    return lesion & ~eroded


def swt_shell(lesion, level):
    """Exact: lesion voxels covered by a non-zero undecimated Haar detail coeff at levels <= level."""
    pad = [(0, (-s) % (2 ** level)) for s in lesion.shape]
    x = np.pad(lesion.astype(float), pad)
    coeffs = pywt.swtn(x, "haar", level=level, start_level=0, trim_approx=False)
    covered = np.zeros(x.shape, bool)
    # swtn returns coarsest first; level index k: coeffs[k] -> level (level - k)
    for k, c in enumerate(coeffs):
        lvl = level - k
        nz = np.zeros(x.shape, bool)
        for key, band in c.items():
            if "d" in key:
                nz |= np.abs(band) > 1e-9
        L = 2 ** lvl                             # support length of a level-lvl Haar coeff
        # pywt.swtn: the coefficient at i covers voxels i .. i+L-1 (checked in 1-D), so voxel v
        # is covered by coefficients at v-L+1 .. v: spread each non-zero coeff forward over
        # L voxels along every axis (periodic, like the SWT itself)
        for ax in range(nz.ndim):
            nz = np.logical_or.reduce([np.roll(nz, sh, axis=ax) for sh in range(L)])
        covered |= nz
    covered = covered[tuple(slice(0, s) for s in lesion.shape)]
    return lesion & covered


def process(path):
    m = nib.load(path).get_fdata() > 0.5
    lab, n = ndimage.label(m, structure=STRUCT26)
    if n == 0:
        return [], None
    objs = ndimage.find_objects(lab)
    rows = []
    for i, sl in enumerate(objs, start=1):
        sl = tuple(slice(max(s.start - 10, 0), s.stop + 10) for s in sl)
        comp = lab[sl] == i
        vol = int(comp.sum())
        if vol < MIN_SIZE:
            continue
        level, score = wavelet_scale(comp)
        rows.append(dict(scan=os.path.basename(path), lesion=i, volume=vol,
                         wav_level=level, wav_score=score))
    # voxel-level boundary comparison on the whole mask (components >= MIN_SIZE)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, np.where(sizes >= MIN_SIZE)[0] + 1)
    dist = ndimage.distance_transform_edt(keep)
    dbl = keep & (dist <= 1.0)
    # exact undecimated Haar (pywt.swtn) on the mask's bounding box (+8 voxels of background)
    bb = ndimage.find_objects(keep.astype(int))[0]
    bb = tuple(slice(max(s.start - 8, 0), min(s.stop + 8, keep.shape[d])) for d, s in enumerate(bb))
    w1 = np.zeros_like(keep); w2 = np.zeros_like(keep)
    w1[bb] = swt_shell(keep[bb], 1)
    w2[bb] = swt_shell(keep[bb], 2)              # covered by a non-zero detail at level 1 or 2
    vox = dict(scan=os.path.basename(path), lesion_vox=int(keep.sum()), dbl_boundary=int(dbl.sum()),
               wav_edge=int(w1.sum()), wav_near=int((w2 & ~w1).sum()),
               wav_interior=int((keep & ~w2).sum()),
               both_boundary=int((dbl & w1).sum()), dbl_only=int((dbl & ~w1).sum()),
               wav_edge_only=int((w1 & ~dbl).sum()))
    return rows, vox


def swt_check(paths, n=6):
    """Compare the closed-form chessboard shells with an explicit pywt.swtn computation."""
    out = []
    for p in paths[:n]:
        m = nib.load(p).get_fdata() > 0.5
        sl = ndimage.find_objects(m.astype(int))[0]
        sl = tuple(slice(max(s.start - 12, 0), s.stop + 12) for s in sl)
        crop = m[sl]
        for lvl, r in ((1, 1), (2, 3)):
            a, b = chessboard_shell(crop, r), swt_shell(crop, lvl)
            out.append(dict(scan=os.path.basename(p), level=lvl, closed_form=int(a.sum()),
                            swtn=int(b.sum()), agree=float((a == b)[crop].mean())))
    return pd.DataFrame(out)


if __name__ == "__main__":
    paths = sorted(p for p in glob.glob("MSLesSeg_Dataset/train/P*/T*/P*_MASK.nii.gz")
                   if int(re.search(r"/P(\d+)/", p).group(1)) <= 40)
    print(f"{len(paths)} training masks")
    chk = swt_check(paths)
    print("SWT check (closed form vs pywt.swtn):\n", chk.to_string(index=False))
    with Pool(8) as pool:
        res = pool.map(process, paths)
    les = pd.DataFrame([r for rows, _ in res for r in rows])
    vox = pd.DataFrame([v for _, v in res if v is not None])
    os.makedirs("results/phaseA", exist_ok=True)
    les.to_csv("results/phaseA/A2_lesions.csv", index=False)
    vox.to_csv("results/phaseA/A2_boundary_voxels.csv", index=False)
    chk.to_csv("results/phaseA/A2_swt_check.csv", index=False)

    les["msl"] = pd.cut(les.volume, [0, 40, 103, np.inf], right=False, labels=["small", "medium", "large"])
    les["wav"] = pd.cut(les.wav_level, [-1, 1, 2, 99], labels=["small", "medium", "large"])
    print(f"\n{len(les)} lesions. Class counts  MSL: {les.msl.value_counts().to_dict()}  "
          f"wavelet: {les.wav.value_counts().to_dict()}")
    ct = pd.crosstab(les.msl, les.wav, margins=True)
    print("\nMSL (rows) vs wavelet scale (cols):\n", ct)
    print(f"agreement: {(les.msl.astype(str) == les.wav.astype(str)).mean():.3f}")
    # proportion-matched: same class counts as MSL, ranked by width score (ties by volume)
    counts = les.msl.value_counts()[["small", "medium", "large"]].to_numpy()
    order = np.lexsort((les.volume.to_numpy(), les.wav_score.to_numpy()))
    lab = np.empty(len(les), object)
    cuts = np.cumsum(counts)
    for k, name in enumerate(["small", "medium", "large"]):
        lab[order[(cuts[k - 1] if k else 0): cuts[k]]] = name
    les["wav_matched"] = lab
    print("\nMSL vs wavelet scale, proportion-matched:\n", pd.crosstab(les.msl, les.wav_matched))
    print(f"agreement (matched): {(les.msl.astype(str) == les.wav_matched).mean():.3f}")
    from scipy.stats import spearmanr
    print(f"Spearman(volume, width score) = {spearmanr(les.volume, les.wav_score).correlation:.3f}")
    les.to_csv("results/phaseA/A2_lesions.csv", index=False)

    t = vox.sum(numeric_only=True)
    print(f"\nBoundary voxels (lesion voxels {t.lesion_vox}):")
    print(f"  DBL <=1 mm: {t.dbl_boundary} ({t.dbl_boundary/t.lesion_vox:.1%})   "
          f"wavelet edge (L1): {t.wav_edge} ({t.wav_edge/t.lesion_vox:.1%})   "
          f"near-edge (L2): {t.wav_near} ({t.wav_near/t.lesion_vox:.1%})   "
          f"interior: {t.wav_interior} ({t.wav_interior/t.lesion_vox:.1%})")
    print(f"  DBL boundary also wavelet edge: {t.both_boundary/t.dbl_boundary:.1%}; "
          f"wavelet edge also DBL: {t.both_boundary/t.wav_edge:.1%}")
