r"""
.. _ex-apw-mcmv-connectivity:

=========================================================
Connectivity without leakage: pairwise and augmented MCMV
=========================================================

Functional connectivity estimates are confounded by the spatial spread of the
inverse operator. A beamformer that leaks one region into another creates
coupling that does not exist. This example shows on a controlled simulation how
pairwise MCMV (PW-MCMV) and augmented pairwise MCMV (APW-MCMV) remove this
confound, following Nunes et al. (2020).

Three fixed-orientation sources are placed in an EEG sphere model, so no dataset
has to be downloaded. ``A`` and ``C`` are about 2.4 cm apart, so their lead
fields overlap. ``B`` is far from both. ``C`` is coupled to ``B`` through a shared
slow amplitude envelope, while ``A`` has an independent envelope.

``A`` and ``B`` therefore have no common drive. Their realised envelope
correlation over a finite recording is not exactly zero. An envelope varies
slowly, so a recording contains only a limited number of independent envelope
samples, and their sample correlation scatters around zero. This realised value
is known exactly here, and a good estimator should reproduce it. Two effects can
move an estimate away from it.

The first is direct leakage and cancellation. A single-source LCMV reconstructs
each region with a separate filter, so :math:`\hat s_A` is a mixture of every
active source and contains part of ``B`` directly.

The second is indirect leakage. Even when ``A`` and ``B`` are prevented from
leaking into each other with a two-source MCMV, :math:`\hat s_A` still contains a
copy of ``C``. Since ``C`` is coupled to ``B``, this copy correlates with
:math:`\hat s_B`, and a spurious edge remains.

PW-MCMV constrains :math:`\{A, B\}` jointly, so
:math:`\mathbf{w}_A^{\mathsf T}\mathbf{g}_B = 0` exactly and the direct path is
removed. APW-MCMV also adds ``C`` to the beamformer, which places an exact null
:math:`\mathbf{w}_A^{\mathsf T}\mathbf{g}_C = 0` and removes the indirect path.
The leakage coefficient :math:`\alpha_C = \mathbf{w}_A^{\mathsf T}\mathbf{g}_C`
summarises this. It is nonzero for PW-MCMV and zero to machine precision for
APW-MCMV.

Two details follow the paper. Connectivity is the amplitude-envelope correlation
computed without orthogonalisation, because MCMV already removes the leakage.
The weights are built from a covariance limited to the analysis band.
"""
# Authors: Sepehr Shirani <sepehrshirani@gmail.com>, <s.shirani@ucl.ac.uk>
#          Muzhi Wang <muzhi.wang@ucl.ac.uk>
#          Jade Serfaty <jade.serfaty.17@ucl.ac.uk>
# License: BSD-3-Clause

# %%

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.beamformer import apply_lcmv, make_lcmv
from scipy.signal import hilbert

from advance_beamlab import (
    ar1_surrogate_significance,
    augmented_pairwise_mcmv_connectivity,
    make_mcmv,
    pairwise_mcmv_connectivity,
    reconstruct_pairwise_mcmv,
)

# %%
# The EEG forward model uses a standard 10-20 montage on a single-shell sphere and
# is converted to fixed orientation, so the simulated topographies and the
# beamformer's model of them are identical.

montage = mne.channels.make_standard_montage("standard_1020")
ch_names = list(dict.fromkeys(montage.ch_names))
info = mne.create_info(ch_names, sfreq=200.0, ch_types="eeg")
info.set_montage(montage)

sphere = mne.make_sphere_model("auto", "auto", info)
src = mne.setup_volume_source_space(sphere=sphere, pos=12.0)
fwd = mne.make_forward_solution(
    info, trans=None, src=src, bem=sphere, eeg=True, meg=False
)
fwd = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=False)

leadfield = fwd["sol"]["data"]  # (n_channels, n_sources)
source_rr = fwd["source_rr"]
n_channels = len(ch_names)

# %%
# The three sources are chosen. ``A`` is central, ``C`` is a close neighbour about
# 2.4 cm away (so ``A`` leaks into it), and ``B`` is about 9 cm from ``A``.

idx_a = int(np.argmin(np.linalg.norm(source_rr - source_rr.mean(0), axis=1)))
dist_from_a = np.linalg.norm(source_rr - source_rr[idx_a], axis=1)
idx_c = int(np.argmin(np.abs(dist_from_a - 0.024)))
idx_b = int(np.argmin(np.abs(dist_from_a - 0.09)))
rois = [idx_a, idx_b, idx_c]  # matrix order: A=0, B=1, C=2

lead_a = leadfield[:, idx_a]
lead_b = leadfield[:, idx_b]
lead_c = leadfield[:, idx_c]
d_ac = np.linalg.norm(source_rr[idx_a] - source_rr[idx_c]) * 100
print(f"A-C distance: {d_ac:.1f} cm")
d_ab = np.linalg.norm(source_rr[idx_a] - source_rr[idx_b]) * 100
print(f"A-B distance: {d_ab:.1f} cm")

# %%
# Alpha-band (10 Hz) sources with slowly varying amplitude envelopes are
# simulated. ``B`` shares the envelope of ``C`` (a real C-B coupling), and the
# envelope of ``A`` is independent (no real A-B coupling). The sensor data are the
# mixture of the sources through their lead fields, with white sensor noise.

rng = np.random.default_rng(0)
sfreq = 200.0
n_times = int(120 * sfreq)
times = np.arange(n_times) / sfreq


def alpha_carrier(envelope, phase):
    """A 10 Hz carrier modulated by a slow amplitude envelope."""
    return envelope * np.cos(2 * np.pi * 10 * times + phase)


def slow_envelope(seed):
    """A smooth, strictly positive amplitude envelope."""
    smoother = np.exp(-0.5 * (np.arange(-200, 201) / 60) ** 2)
    smoother /= smoother.sum()
    white = np.random.default_rng(seed).standard_normal(n_times)
    raw = np.convolve(white, smoother, "same")
    return 1.0 + 0.8 * (raw - raw.mean()) / raw.std()


env_shared = slow_envelope(1)  # drives both C and B -> genuine coupling
env_a = slow_envelope(2)  # independent -> no true A-B coupling
sig_c = 2.0 * alpha_carrier(env_shared, 0.0)
sig_b = alpha_carrier(env_shared, 1.3)
sig_a = alpha_carrier(env_a, 2.1)

signal = np.outer(lead_a, sig_a) + np.outer(lead_b, sig_b) + np.outer(lead_c, sig_c)
noise = 0.1 * np.abs(lead_a).max() * rng.standard_normal((n_channels, n_times))
data = signal + noise

# %%
# The covariances are estimated. The sources are already narrow-band, so here the
# broadband covariance is the band covariance. A broadband recording would be
# band-pass filtered first and the covariance estimated in the band.
# Resting-state analyses have no baseline, so a diagonal (ad-hoc) noise
# covariance is used, as in the paper.

raw = mne.io.RawArray(data, info)
raw.set_eeg_reference("average", projection=True)
data_cov = mne.compute_covariance(
    mne.make_fixed_length_epochs(raw, duration=2.0), method="empirical"
)
noise_cov = mne.make_ad_hoc_cov(info)
evoked = mne.EvokedArray(raw.get_data(), info, tmin=0.0)
evoked.set_eeg_reference("average", projection=True)


def envelope_correlation(x, y):
    """Signed Pearson correlation of the Hilbert amplitude envelopes.

    This correlates the raw magnitudes. The library's own estimator low-passes
    the envelope at ``envelope_lowpass=0.5`` Hz first, per Nunes et al. Sec. 2.5,
    so the ground truth and the LCMV bar below are computed slightly differently
    from the PW-MCMV and APW-MCMV bars. On these deliberately slow envelopes the
    two agree to 0.003 (-0.1506 against -0.1531 on the spurious edge, 1.0000
    against 0.9999 on the genuine one), which is far below the differences the
    figure is about.
    """
    return float(np.corrcoef(np.abs(hilbert(x)), np.abs(hilbert(y)))[0, 1])


# ground-truth connectivity from the clean source signals
true_ab = envelope_correlation(sig_a, sig_b)
true_cb = envelope_correlation(sig_c, sig_b)

# %%
# LCMV connectivity
# -----------------
# Each region is reconstructed with a separate single-source, unit-gain LCMV, and
# the envelopes are correlated.

lcmv = make_lcmv(
    evoked.info,
    fwd,
    data_cov,
    reg=0.05,
    noise_cov=noise_cov,
    pick_ori=None,
    weight_norm=None,
)
lcmv_tc = apply_lcmv(evoked, lcmv).data
lcmv_ab = envelope_correlation(lcmv_tc[idx_a], lcmv_tc[idx_b])
lcmv_cb = envelope_correlation(lcmv_tc[idx_c], lcmv_tc[idx_b])

# %%
# PW-MCMV connectivity
# --------------------
# Every pair is reconstructed with a two-source MCMV. The envelope correlation is
# computed by this package and not by ``mne-connectivity``, because the paper
# low-passes each envelope at 0.5 Hz (``envelope_lowpass``) before correlating.

conn_pw = pairwise_mcmv_connectivity(
    evoked,
    evoked.info,
    fwd,
    data_cov,
    rois,
    method="envelope",
    noise_cov=noise_cov,
    absolute=False,
)

# %%
# Selecting edges for re-estimation
# ---------------------------------
# APW-MCMV costs more than PW-MCMV (a beamformer of higher order for each pair), so
# the paper applies it only to edges that pass a significance test. The test is
# :func:`~advance_beamlab.ar1_surrogate_significance`. It fits an AR(1) model to
# the reconstructed time course of each region, builds surrogates with the same
# temporal smoothness and no coupling, and thresholds the Fisher-transformed
# connectivity against this null with Benjamini-Hochberg FDR control.
#
# The test needs one representative time course per region.
# :func:`~advance_beamlab.reconstruct_pairwise_mcmv` provides them. It is the
# function underneath ``pairwise_mcmv_connectivity`` and returns the
# leakage-corrected reconstruction of every pair.

pairs, pair_tcs = reconstruct_pairwise_mcmv(
    evoked, evoked.info, fwd, data_cov, rois, noise_cov=noise_cov
)
reference = np.empty((len(rois), evoked.data.shape[1]))
for i in range(len(rois)):
    k, row = next(
        (k, r)
        for k, pr in enumerate(pairs)
        for r, member in enumerate(pr)
        if member == i
    )
    reference[i] = pair_tcs[k][row]

screen = ar1_surrogate_significance(
    conn_pw,
    reference,
    method="envelope",
    sfreq=evoked.info["sfreq"],
    n_surrogates=200,
    random_state=0,
)
labels = ("A", "B", "C")
for i in range(3):
    for j in range(i + 1, 3):
        verdict = "retained" if screen[i, j] else "rejected"
        print(f"{labels[i]}-{labels[j]}: r = {conn_pw[i, j]:+.3f}   {verdict}")

# %%
# The test keeps the real ``B``--``C`` coupling, keeps ``A``--``C``, and rejects
# ``A``--``B``.
#
# The rejection of ``A``--``B`` is correct. PW-MCMV has already reduced that edge
# to -0.093, and a test calibrated against an AR(1) null is designed to discard
# such a small residual. In this simulation the spurious edge would not reach
# APW-MCMV at all, so the two corrections complement each other.
#
# Keeping ``A``--``C`` is the harder case, and it is not an error of the
# estimator. PW-MCMV gives -0.143 against a realised value of -0.151, so the
# estimate is accurate. The test asks whether a correlation of this size could
# arise by chance from two independent slow envelopes, and over a finite
# recording the answer is close to the threshold. The test assesses the observed
# statistic and not the generative model.
#
# APW-MCMV connectivity
# ---------------------
# To apply the augmentation to the edge this example is about, APW-MCMV is given a
# mask that also includes ``A``--``B``, in place of the output of the test. In a
# real analysis ``screen`` would be passed directly. For the A-B pair, ``C`` is
# added to the beamformer, because it lies within 4 cm of ``A`` and has a
# significant edge.

significance = np.array(screen)
significance[0, 1] = significance[1, 0] = True  # force the A-B pair through
conn_apw = augmented_pairwise_mcmv_connectivity(
    evoked,
    evoked.info,
    fwd,
    data_cov,
    rois,
    conn_pw,
    significance,
    positions=source_rr[rois],
    method="envelope",
    noise_cov=noise_cov,
    absolute=False,
)

# %%
# The leakage coefficient :math:`\alpha_C` shows the mechanism. The pairwise
# filter for ``A`` passes part of ``C`` (a nonzero value), and adding ``C`` to the
# beamformer nulls it to machine precision.

filt_pw = make_mcmv(
    evoked.info,
    fwd,
    data_cov,
    sources=[idx_a, idx_b],
    noise_cov=noise_cov,
    weight_norm="unit-gain",
)
filt_apw = make_mcmv(
    evoked.info,
    fwd,
    data_cov,
    sources=[idx_a, idx_b, idx_c],
    noise_cov=noise_cov,
    weight_norm="unit-gain",
)
alpha_c_pw = abs(float(filt_pw["weights"][0] @ lead_c))
alpha_c_apw = abs(float(filt_apw["weights"][0] @ lead_c))

print(f"\n{'':14s}{'A-B (spurious)':>16s}{'C-B (genuine)':>16s}")
print(f"{'ground truth':14s}{true_ab:16.3f}{true_cb:16.3f}")
print(f"{'LCMV':14s}{lcmv_ab:16.3f}{lcmv_cb:16.3f}")
print(f"{'PW-MCMV':14s}{conn_pw[0, 1]:16.3f}{conn_pw[1, 2]:16.3f}")
print(f"{'APW-MCMV':14s}{conn_apw[0, 1]:16.3f}{conn_apw[1, 2]:16.3f}")
print(f"\nleakage alpha_C:  PW-MCMV = {alpha_c_pw:.3f}   APW-MCMV = {alpha_c_apw:.1e}")

# %%
# Error of each estimate
# ----------------------
# The figure shows the error of each edge, :math:`|\hat r - r_{\mathrm{true}}|`,
# and not the raw value.
#
# The true A-B correlation is not exactly zero. ``A`` and ``B`` have independent
# envelopes, but an envelope varies slowly, so a finite recording contains only a
# limited number of independent envelope samples, and their sample correlation
# differs a little from zero by chance. Each method should recover this realised
# value, which is printed above, and not zero.
#
# LCMV is far off on the A-B edge and has the wrong sign. PW-MCMV removes the
# direct leakage and most of the error. APW-MCMV, which also nulls ``C``, recovers
# the realised value almost exactly. The right panel shows that none of this
# affects the real C-B coupling.

methods = ["LCMV", "PW-MCMV", "APW-MCMV"]
ab_values = [lcmv_ab, conn_pw[0, 1], conn_apw[0, 1]]
cb_values = [lcmv_cb, conn_pw[1, 2], conn_apw[1, 2]]
ab_err = [abs(v - true_ab) for v in ab_values]
cb_err = [abs(v - true_cb) for v in cb_values]
# C0 = established baseline, C1 = intermediate, C3 = the method being introduced,
# following the gallery-wide convention (Wong colourblind-safe cycle).
colors = ["C0", "C1", "C3"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, err, val, name in (
    (ax1, ab_err, ab_values, "A-B edge (spurious)"),
    (ax2, cb_err, cb_values, "C-B edge (genuine)"),
):
    bars = ax.bar(methods, err, color=colors, zorder=3)
    ax.bar_label(bars, labels=[f"{v:+.3f}" for v in val], padding=3, fontsize=9)
    ax.set_title(name, loc="left")
    # Each panel scaled to its own errors. Held to a common limit, the panel
    # whose errors are the smaller was flattened to the axis: its bars had no
    # readable height and the smallest read as missing data rather than as a
    # near-zero error. The comparison the figure is making is between the three
    # methods within an edge, not between the two edges, so a shared limit buys
    # nothing and costs the right-hand panel entirely.
    ax.set_ylim(0, max(err) * 1.35)
    ax.grid(axis="x", visible=False)
ax1.set_ylabel(r"$|\hat r - r_{\mathrm{true}}|$")
fig.suptitle(
    "Error against the realised ground truth (bar labels are the estimates themselves)"
)
fig.tight_layout()

# %%
# The leakage coefficient
# -----------------------
# On a log scale, the leakage :math:`\alpha_C = \mathbf{w}_A^{\mathsf T}\mathbf{g}_C`
# falls from 0.17 for PW-MCMV to zero at machine precision once APW-MCMV adds ``C``.
# This exact null removes the indirect leakage path.

fig2, ax = plt.subplots(figsize=(5, 4.2))
ax.bar(
    ["PW-MCMV\n(leaks C)", "APW-MCMV\n(nulls C)"],
    [alpha_c_pw, max(alpha_c_apw, 1e-18)],
    color=["C1", "C3"],
)
ax.set_yscale("log")
# Give the axis a decade above the taller bar. Left to autoscale, the top of
# that bar sat above the highest labelled tick, so the one value the figure
# exists to report could not be read off the axis at all.
ax.set_ylim(top=10.0 ** np.ceil(np.log10(alpha_c_pw) + 0.35))
ax.set_ylabel(r"$|\alpha_C| = |\mathbf{w}_A^{\mathsf{T}} \mathbf{g}_C|$")
ax.set_title("Leakage onto the conductor C")
fig2.tight_layout()

# %%
# PW-MCMV suppresses ``C`` only through the data-adaptive inverse, which leaves a
# residual that biases the connectivity, while APW-MCMV removes it with an
# explicit constraint. In a clean scene with three sources the bias of the
# envelope correlation is modest, because the adaptive inverse already
# suppresses most of ``C``. In realistic resting-state data with many sources the
# indirect leakage adds up over many neighbouring regions, and this is where
# APW-MCMV gains most (Nunes et al., 2020).

# %%
# On a real recording
# -------------------
# Everything above is simulated, which is why the ground truth is known. This
# section runs the same pipeline on real MEG: 60 s of the MNE ``sample``
# recording, gradiometers only, filtered to the alpha band, with four regions
# taken from the anatomical parcellation.
#
# There is no ground truth here, so no claim is made about which estimate is
# correct. The section shows the sequence of calls in a real analysis.

raw = mne.io.read_raw_fif(
    mne.datasets.sample.data_path()
    / "MEG"
    / "sample"
    / "sample_audvis_filt-0-40_raw.fif",
    preload=True,
)
raw.pick("grad").filter(8, 12).crop(0, 60)
subjects_dir = mne.datasets.sample.data_path() / "subjects"

fwd_real = mne.read_forward_solution(
    mne.datasets.sample.data_path()
    / "MEG"
    / "sample"
    / "sample_audvis-meg-oct-6-fwd.fif"
)
fwd_real = mne.convert_forward_solution(fwd_real, force_fixed=True, use_cps=True)
fwd_real = mne.pick_channels_forward(fwd_real, raw.ch_names, ordered=True)

names = (
    "transversetemporal-lh",
    "transversetemporal-rh",
    "pericalcarine-lh",
    "pericalcarine-rh",
)
parc = {
    lab.name: lab
    for lab in mne.read_labels_from_annot("sample", "aparc", subjects_dir=subjects_dir)
    if lab.name in names
}
src_real = fwd_real["src"]


def label_centre(label):
    """One representative grid index per label, as PW-MCMV takes point sources.

    The representative point has to be chosen in space. Taking the median of the
    vertices' positions in ``vertno`` instead, which is what this function used
    to do, picks out the median FreeSurfer vertex number: an ordering with no
    geometric meaning at all. It put three of these four regions outside their
    own label, the auditory ones about 4 cm away in precentral cortex and in no
    label at all, while the rows below were still captioned aud-L and aud-R.
    """
    offset = 0 if label.hemi == "lh" else src_real[0]["nuse"]
    hemi = src_real[0] if label.hemi == "lh" else src_real[1]
    shared = np.intersect1d(hemi["vertno"], label.vertices)
    idx = np.array([offset + int(np.where(hemi["vertno"] == v)[0][0]) for v in shared])
    pos = fwd_real["source_rr"][idx]
    return int(idx[np.argmin(np.linalg.norm(pos - pos.mean(0), axis=1))])


rois_real = [label_centre(parc[n]) for n in names]

# Check the regions are where they are said to be, rather than trusting that
# they are. Each chosen grid point must be a vertex of the label it stands for.
for name, roi in zip(names, rois_real, strict=True):
    hemi_src = src_real[0] if parc[name].hemi == "lh" else src_real[1]
    offset = 0 if parc[name].hemi == "lh" else src_real[0]["nuse"]
    vertex = hemi_src["vertno"][roi - offset]
    assert vertex in parc[name].vertices, f"{name} representative is outside its label"
print(f"region representatives (all inside their own label): {rois_real}")

epochs_real = mne.make_fixed_length_epochs(raw, duration=4.0, preload=True)
cov_real = mne.compute_covariance(epochs_real, method="shrunk")
noise_real = mne.make_ad_hoc_cov(raw.info)

conn_real = pairwise_mcmv_connectivity(
    raw,
    raw.info,
    fwd_real,
    cov_real,
    rois_real,
    method="envelope",
    noise_cov=noise_real,
)

pairs_real, tcs_real = reconstruct_pairwise_mcmv(
    raw, raw.info, fwd_real, cov_real, rois_real, noise_cov=noise_real
)
ref_real = np.empty((len(rois_real), np.asarray(tcs_real[0]).shape[-1]))
for i in range(len(rois_real)):
    k, row = next(
        (k, r) for k, pr in enumerate(pairs_real) for r, m in enumerate(pr) if m == i
    )
    ref_real[i] = tcs_real[k][row]

mask_real = ar1_surrogate_significance(
    conn_real,
    ref_real,
    method="envelope",
    sfreq=raw.info["sfreq"],
    n_surrogates=100,
    random_state=0,
)
conn_apw_real = augmented_pairwise_mcmv_connectivity(
    raw,
    raw.info,
    fwd_real,
    cov_real,
    rois_real,
    conn_real,
    mask_real,
    method="envelope",
    noise_cov=noise_real,
)

short = ["aud-L", "aud-R", "vis-L", "vis-R"]
print(
    f"significant edges after the AR(1) screen: {int(np.asarray(mask_real).sum() // 2)}"
)
for i in range(len(short)):
    for j in range(i + 1, len(short)):
        flag = "*" if np.asarray(mask_real)[i, j] else " "
        print(
            f"  {short[i]:>5} - {short[j]:<5} {flag}  PW {conn_real[i, j]:.3f}   "
            f"APW {conn_apw_real[i, j]:.3f}"
        )

# %%
# One edge changes and the others do not, as the augmentation rule predicts. Two
# conditions decide this. A pair is considered only if it passed the test. The
# loop starts with ``if not significance[i, j]: continue``, so the four
# non-significant pairs keep their PW-MCMV value and are not tested for
# neighbours, which leaves two candidates. Among these, APW-MCMV adds a region to
# the beamformer of the pair only if the region is in the list passed in, lies
# within ``radius`` of one region of the pair, and has a significant edge itself.
# Of the two pairs tested, only ``aud-R``-``vis-L`` has such a neighbour. The two
# pericalcarine regions are about 3 cm apart, well inside the 4 cm ``radius``, and
# their own edge passes the AR(1) test, so ``vis-R`` is added to the filter of
# that pair and the order rises from two to three. The value changes from 0.255 to
# 0.261.
#
# A change this small is expected for such a sparse set. One extra region in a
# layout of four carries little indirect leakage, and the augmentation is meant
# for dense parcellations, in which a pair has several neighbours close enough to
# leak into it.
#
# An earlier version of this example reported that the two matrices were
# identical. The arithmetic was right but the reason was not. The regions had
# been chosen by the median of their vertex numbers and not of their positions,
# so the four were 4 to 8 cm apart with none inside the radius, and nothing in
# the printed output showed the error.

# sphinx_gallery_thumbnail_number = 1
