"""
.. _ex-mcmv-auditory:

===================================================
MCMV joint reconstruction of correlated MEG sources
===================================================

A single-source LCMV reconstructs each location with its own filter. When two
sources are correlated in time, as the left and right auditory cortices are
during binaural stimulation, each filter treats the other source as interference
and partly nulls it. The recovered time courses are then attenuated, and each
contains part of the other.

The multi-source (MCMV) beamformer constrains all sources in one set of filters.
Each filter passes its own source with unit gain and places an exact null on the
other constrained sources (Moiseev et al., 2011, Eq. 5). In this example the two
auditory sources are located with an ordinary LCMV, and the LCMV time course of
each source is compared with the joint MCMV reconstruction.

The covariances are estimated with shrinkage, which handles the different scales
of magnetometers and gradiometers, and the forward model is the full whole-brain
BEM solution. MCMV constrains only the two chosen sources, so the source space
does not need to be decimated.
"""
# Authors: Sepehr Shirani <sepehrshirani@gmail.com>, <s.shirani@ucl.ac.uk>
#          Muzhi Wang <muzhi.wang@ucl.ac.uk>
#          Jade Serfaty <jade.serfaty.17@ucl.ac.uk>
# License: BSD-3-Clause

# %%

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.beamformer import apply_lcmv, apply_lcmv_cov, make_lcmv
from mne.minimum_norm import apply_inverse, make_inverse_operator

from advance_beamlab import apply_mcmv, apply_mcmv_cov, make_mcmv

data_path = mne.datasets.sample.data_path()
meg = data_path / "MEG" / "sample"
subjects_dir = data_path / "subjects"

# %%
# The auditory epochs (left and right stimulation), the evoked response and the
# shrinkage covariances of the active and baseline periods are loaded.

raw = mne.io.read_raw_fif(meg / "sample_audvis_filt-0-40_raw.fif", preload=True)
events = mne.read_events(meg / "sample_audvis_filt-0-40_raw-eve.fif")
raw.pick("meg")
epochs = mne.Epochs(
    raw,
    events,
    {"Auditory/Left": 1, "Auditory/Right": 2},
    tmin=-0.2,
    tmax=0.25,
    baseline=(None, 0.0),
    preload=True,
)
evoked = epochs.average()

# The active window is the N100 (80-130 ms), not the whole post-stimulus epoch.
# This matters, and it is the main practical lesson of this example: a beamformer
# is tuned by the covariance it is built from. Restricted to the N100 the two
# auditory sources are strongly correlated, r = +0.82 between their jointly
# reconstructed traces, which is the regime MCMV exists for.
#
# Widening the window to 50-200 ms does remove the MCMV advantage, but not by the
# route it is tempting to give. Held at these same two vertices the pair does not
# decorrelate at all: r goes to +0.94, and MCMV still gains 1.97 and 1.71 times.
# What changes is the choice of locations. The single-source LCMV peaks that this
# example constrains move over the wider window, the left one by 25 mm out of
# superior temporal cortex and into middle temporal, and it is constraining that
# different pair which costs MCMV the gain.
#
# One caution about measuring the correlation at all, because it is easy to get
# backwards and this example is where the mistake would show. Those numbers come
# from the joint reconstruction. Read the correlation off the per-source LCMV
# traces instead and the same N100 window gives r = -0.09, so a strongly
# correlated pair reads as uncorrelated through the very filter whose
# cancellation the correlation was meant to explain. Estimate it with the joint
# filter.
data_cov = mne.compute_covariance(epochs, tmin=0.08, tmax=0.13, method="shrunk")
noise_cov = mne.compute_covariance(epochs, tmin=None, tmax=0.0, method="shrunk")

# %%
# The forward model is the full whole-brain BEM solution with fixed orientation
# normal to the cortical surface.

fwd = mne.read_forward_solution(meg / "sample_audvis-meg-eeg-oct-6-fwd.fif")
fwd = mne.pick_types_forward(fwd, meg=True, eeg=False)
fwd = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=True)

# %%
# The two auditory sources are located with a standard LCMV, as the strongest
# vertex in each hemisphere.

lcmv = make_lcmv(
    evoked.info,
    fwd,
    data_cov,
    reg=0.05,
    noise_cov=noise_cov,
    pick_ori=None,
    weight_norm="unit-noise-gain",
)
stc_pow = apply_lcmv_cov(data_cov, lcmv)

n_lh = len(stc_pow.vertices[0])
lh_idx = int(np.argmax(stc_pow.data[:n_lh]))
rh_idx = n_lh + int(np.argmax(stc_pow.data[n_lh:]))
sources = [lh_idx, rh_idx]
print(f"selected sources (left, right hemisphere): {sources}")

# %%
# The LCMV power map shows the localisation. The two auditory sources selected
# above are the bilateral peaks on the inflated cortex, and MCMV constrains these
# two locations together.

try:
    brain = stc_pow.plot(
        subject="sample",
        subjects_dir=subjects_dir,
        # "split", not "both". With hemi="both" the two inflated surfaces are
        # offset along x and a single lateral camera looks straight down that
        # axis, so the near hemisphere hides the far one completely: the figure
        # would show only the right hemisphere while the text below claims both.
        # "split" gives each hemisphere its own panel and its own camera.
        hemi="split",
        views="lateral",
        size=(1000, 500),
        clim=dict(kind="percent", lims=[90, 95, 99]),
        time_viewer=False,  # static image: no interactive picking (offscreen-safe)
        # Three labels, not the default eight. Eight five-character values do
        # not fit the bar's width and were drawn butted together as one run of
        # digits. The title is what makes the remaining numbers mean anything.
        add_data_kwargs=dict(
            colorbar_kwargs=dict(
                n_labels=3, fmt="%.2f", title="LCMV power (unit-noise-gain)"
            )
        ),
    )
except Exception as exc:  # 3-D rendering is optional
    brain = None
    print(f"3-D brain plot skipped (no working 3-D backend): {exc}")

# The rendered surface is screenshotted into a matplotlib axis rather than left
# for a 3-D scraper to find. See doc/conf.py for why: it is what makes the
# figure appear correctly in the built documentation, and it keeps the window
# open, which the CI runner needs.
if brain is not None:
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    shot = brain.screenshot()
    ax.imshow(shot)
    ax.set_axis_off()
    # "split" puts one hemisphere in each half of the render, and nothing in the
    # image says which. In a figure whose subject is a bilateral pair that is
    # the one thing a reader has to be told.
    for frac, side in ((0.25, "Left hemisphere"), (0.75, "Right hemisphere")):
        ax.text(
            frac * shot.shape[1],
            0.03 * shot.shape[0],
            side,
            ha="center",
            va="top",
            fontsize=10,
        )

# %%
# The joint MCMV filter for the two sources and a separate LCMV filter for each
# are built with unit gain, so that the recovered amplitudes can be compared
# directly. Unit gain gives the physical source amplitude, so the two
# beamformers agree exactly when there is nothing to cancel and differ only
# through the cancellation of correlated sources. With unit-noise-gain they would
# differ even for independent sources.

lcmv_ug = make_lcmv(
    evoked.info,
    fwd,
    data_cov,
    reg=0.05,
    noise_cov=noise_cov,
    pick_ori=None,
    weight_norm=None,  # unit gain: physical source amplitude
)
mcmv = make_mcmv(
    evoked.info,
    fwd,
    data_cov,
    sources=sources,
    noise_cov=noise_cov,
    weight_norm="unit-gain",
)
s_mcmv = apply_mcmv(evoked, mcmv)  # (2, n_times)
s_lcmv = apply_lcmv(evoked, lcmv_ug).data[sources]  # (2, n_times)

# Both correlations, printed, because the paragraph at the top of this example
# quotes them and because reading one off the wrong filter reverses the sign.
_win = (evoked.times >= 0.08) & (evoked.times <= 0.13)
print(
    "source correlation over the covariance window: joint (MCMV) "
    f"r = {np.corrcoef(s_mcmv[0, _win], s_mcmv[1, _win])[0, 1]:+.2f}, "
    f"per-source (LCMV) r = {np.corrcoef(s_lcmv[0, _win], s_lcmv[1, _win])[0, 1]:+.2f}"
)

# %%
# The MCMV null on the source in the other hemisphere removes the cancellation
# of the shared signal, so the joint auditory time courses have a larger
# amplitude than the separate LCMV traces. The peak-amplitude ratio in each panel
# shows how much the LCMV trace is attenuated. Both ratios are above one here,
# and clearly so in the left hemisphere. With the wider covariance window
# ``tmin=0.05, tmax=0.2`` both ratios fall to about one. The auditory pair does
# not decorrelate in that window, but the wider window moves the LCMV peaks that
# this example constrains.

times = evoked.times * 1e3
post = evoked.times >= 0.0
# sharey as well as sharex: both panels plot source amplitude, and on separate
# limits a millimetre of ink meant a different amplitude in each, which is
# exactly the comparison the figure is for.
fig, axes = plt.subplots(
    2, 1, sharex=True, sharey=True, figsize=(7, 5), constrained_layout=True
)
for ax, i, hemi in zip(axes, range(2), ("Left", "Right"), strict=True):
    ratio = np.abs(s_mcmv[i, post]).max() / np.abs(s_lcmv[i, post]).max()
    ax.plot(times, s_lcmv[i], color="C0", label="LCMV (per-source)")
    ax.plot(times, s_mcmv[i], color="C3", label="MCMV (joint)")
    ax.axvline(0, color="k", lw=0.5)
    ax.set(
        title=f"{hemi} auditory source  (MCMV/LCMV peak = {ratio:.2f})",
        ylabel="amplitude (Am)",
    )
    if ax is axes[0]:
        ax.legend(loc="upper right")
axes[-1].set_xlabel("time (ms)")

# %%
# MCMV also returns the joint source covariance directly
# (:func:`~advance_beamlab.apply_mcmv_cov`), which separate LCMV filters do not.
# Normalised to a correlation matrix, its off-diagonal is the recovered coupling
# between the two hemispheres.

src_cov = apply_mcmv_cov(data_cov, mcmv)
std = np.sqrt(np.diag(src_cov))
src_corr = src_cov / np.outer(std, std)  # scale-invariant correlation matrix

fig, ax = plt.subplots(constrained_layout=True, figsize=(4.2, 3.6))
im = ax.imshow(src_corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.grid(False)  # the global grid was being drawn across the cells
ax.set(
    xticks=[0, 1],
    yticks=[0, 1],
    xticklabels=["Left", "Right"],
    yticklabels=["Left", "Right"],
    title=f"MCMV source coupling\nrecovered correlation r = {src_corr[0, 1]:.2f}",
)
for a in range(2):
    for b in range(2):
        # Read the ink off the cell it sits on rather than off a threshold in
        # the data: RdBu_r only darkens near the ends of its range, so a cut at
        # some correlation guesses at where that happens. Fixed black put the
        # two diagonal labels on the darkest red in the map, well under any
        # readable contrast.
        red, green, blue, _ = im.cmap(im.norm(src_corr[a, b]))
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax.text(
            b,
            a,
            f"{src_corr[a, b]:.2f}",
            ha="center",
            va="center",
            color="w" if luminance < 0.5 else "k",
        )
fig.colorbar(im, ax=ax, label="correlation")

# %%
# Comparison with minimum-norm methods
# ------------------------------------
# dSPM and eLORETA answer a different question from a beamformer. The
# minimum-norm operator is linear. It is built from the forward model and the
# noise covariance only and does not use the data covariance, so it is not
# affected by the cancellation of correlated sources. It places no adaptive null,
# so there is nothing to cancel with. A beamformer gains its selectivity by
# adapting to the data, and with it the cancellation problem. MCMV keeps the
# adaptive filter and removes the cancellation for sources that can be named in
# advance.
#
# The beamformer is not sharper on this recording. Measured in the same way for
# all three methods, as the fraction of cortex above half the peak for the
# absolute source amplitude at the same time point, the three are similar, and
# dSPM is the most compact. Resolution does not separate the methods here. Their
# behaviour with correlated sources does.

inv = make_inverse_operator(
    evoked.info, fwd, noise_cov, loose=0.0, depth=None, verbose=False
)
peak_time = 0.1
extent = {}
for method in ("dSPM", "eLORETA"):
    stc = apply_inverse(evoked, inv, lambda2=1.0 / 9.0, method=method, verbose=False)
    amp = np.abs(stc.data[:, np.argmin(np.abs(stc.times - peak_time))])
    extent[method] = float((amp > 0.5 * amp.max()).mean())
stc_lcmv = apply_lcmv(evoked, lcmv)
amp = np.abs(stc_lcmv.data[:, np.argmin(np.abs(stc_lcmv.times - peak_time))])
extent["LCMV"] = float((amp > 0.5 * amp.max()).mean())

for name in ("dSPM", "eLORETA", "LCMV"):
    print(f"{name:8s}: {extent[name]:6.1%} of vertices above half maximum")

fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
names = ["dSPM", "eLORETA", "LCMV"]
bars = ax.bar(names, [extent[n] * 100 for n in names], color=["C0", "C0", "C3"])
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set(ylabel="cortex above half maximum (%)", ylim=(0, max(extent.values()) * 130))
ax.set_title(
    "Comparable spatial extent at the N100: resolution is not the difference",
    loc="left",
    fontsize=10,
)
ax.grid(axis="x", visible=False)

# %%
# On this dataset the choice therefore depends on the question. For a map with
# no assumption about the number of sources and no risk of cancellation, a linear
# method is the safer default. For named locations whose time courses have to be
# recovered without cancelling each other, such as the bilateral auditory pair
# here, the joint constraint is the appropriate tool. This example covers the
# second case.

# sphinx_gallery_thumbnail_number = 1
