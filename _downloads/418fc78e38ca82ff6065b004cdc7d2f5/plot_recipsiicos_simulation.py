r"""
.. _ex-recipsiicos-simulation:

=========================================================
ReciPSIICOS and LCMV with increasing source correlation
=========================================================

An LCMV beamformer minimises the output power under a unit-gain constraint. When
two sources are correlated, the filter can lower its output power by passing a
scaled copy of the other source, which cancels the target it should pass. The
recovered amplitude falls as the correlation rises.

ReciPSIICOS :footcite:`KuznetsovaEtAl2021` deals with this before the beamformer
is built. From the forward model alone it constructs a projector that suppresses
the cross-product (coupling) part of the sensor covariance and keeps the
auto-product (power) part, and it applies this projector to the data covariance.
The result approximates the covariance that would have been measured if the same
sources had been uncorrelated, so an ordinary LCMV built on it has nothing to
cancel.

The example increases the correlation from 0 to 0.99, measures what each method
recovers, and then shows how to choose the single free parameter of the method,
the projection rank.

The sources are simulated, but on the BEM forward of the MNE ``sample`` dataset
and not on a sphere. ReciPSIICOS builds its projector from the forward model, so
the forward model determines how well the power and correlation subspaces
separate. On a single-shell sphere ``method='recipsiicos'`` hardly separates them.
On a 60-channel EEG sphere it keeps 0.99 of the power subspace and 0.87 of the
correlation subspace at :math:`K^*`, which gives the automatic rank criterion
nothing to work with. ``'whitened'`` separates them well even there (0.83 against
0.16), so the problem lies with the projector and not with spherical models in
general. A realistic forward is the setting in which the method was developed
and validated, and it is used here.

:ref:`ex-mcmv-simulation` treats the same cancellation by constraining the
sources jointly, and :ref:`ex-recipsiicos-auditory` runs this method on real
recorded data.

References
----------
.. footbibliography::
"""

# Authors: Sepehr Shirani <sepehrshirani@gmail.com>, <s.shirani@ucl.ac.uk>
#          Muzhi Wang <muzhi.wang@ucl.ac.uk>
#          Jade Serfaty <jade.serfaty.17@ucl.ac.uk>
# License: BSD-3-Clause

# %%

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne import Label
from mne.beamformer import apply_lcmv, apply_lcmv_cov, make_lcmv
from mne.forward import restrict_forward_to_label

from advance_beamlab import (
    make_recipsiicos_cov,
    make_recipsiicos_lcmv,
    recipsiicos_rank_curve,
)

mne.set_log_level("ERROR")

# %%
# The gradiometer forward of the ``sample`` dataset is decimated to a coarse
# grid that still covers the whole brain. The projector has to span the space in
# which the energy of the covariance lies, so it would be wrong to restrict it to
# one region. Decimation only keeps the correlation Gram matrix, which grows with
# the square of the number of sources, small enough to compute.

data_path = mne.datasets.sample.data_path()
meg = data_path / "MEG" / "sample"

info = mne.io.read_info(meg / "sample_audvis_filt-0-40_raw.fif")
info = mne.pick_info(info, mne.pick_types(info, meg="grad", eeg=False, exclude="bads"))

fwd = mne.read_forward_solution(meg / "sample_audvis-meg-eeg-oct-6-fwd.fif")
fwd = mne.pick_types_forward(fwd, meg="grad", eeg=False)
fwd = restrict_forward_to_label(
    fwd,
    [
        Label(fwd["src"][h]["vertno"][::28], hemi=hemi, subject="sample")
        for h, hemi in enumerate(("lh", "rh"))
    ],
)
fwd = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=True)

common = [ch for ch in info["ch_names"] if ch in fwd["sol"]["row_names"]]
info = mne.pick_info(info, [info["ch_names"].index(ch) for ch in common])
gain = np.asarray(fwd["sol"]["data"])[
    [fwd["sol"]["row_names"].index(ch) for ch in common]
]
source_rr = fwd["source_rr"]
print(f"{fwd['nsource']} sources, {gain.shape[0]} gradiometers")

# %%
# One source is placed in each hemisphere, about 12 cm apart. In this bilateral
# configuration the cancellation of correlated sources is a well-known problem.

n_lh = len(fwd["src"][0]["vertno"])
left = int(np.argmin(source_rr[:n_lh, 0]))
right = n_lh + int(np.argmax(source_rr[n_lh:, 0]))
sources = [left, right]
sep_cm = np.linalg.norm(source_rr[left] - source_rr[right]) * 100
print(f"source separation: {sep_cm:.1f} cm")

# %%
# Choosing the projection rank
# ----------------------------
# The rank is the only free parameter of the method. ``recipsiicos_rank_curve``
# reports, for every rank, how much of the source-power subspace and of the
# correlation subspace remains after the projection. A useful rank keeps the power
# and removes the correlation, and ``return_optimal=True`` returns the 45-degree
# point of this trade-off.

ranks, p_pwr, p_cor, k_opt = recipsiicos_rank_curve(
    fwd, info, method="whitened", return_optimal=True
)
print(
    f"K* = {k_opt}: retains {p_pwr[k_opt - 1]:.1%} of the power subspace "
    f"and {p_cor[k_opt - 1]:.1%} of the correlation subspace"
)

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(ranks, p_pwr, color="C3", label="power subspace retained")
ax.plot(ranks, p_cor, color="C0", label="correlation subspace retained")
ax.axvline(k_opt, color="k", ls="--", lw=1.2, label=f"$K^*$ = {k_opt}")
# The interesting part of the curve is the neighbourhood of K*, so the axis
# stops at twice it. Drawn to the full range the entire trade-off (and the
# selected rank with it) was compressed into the left fifth of the panel, with
# the rest two flat lines carrying no information.
ax.set(
    xlabel="projection rank $K$",
    ylabel="retained energy fraction",
    ylim=(0, 1.05),
    xlim=(0, min(int(ranks[-1]), 2 * k_opt)),
)
ax.set_title("The rank trade-off, and the rank it selects", loc="left")
ax.legend(loc="center right")
fig.tight_layout()

# %%
# The pair is simulated at a given correlation and the amplitude recovered by
# each beamformer is measured. Both use unit gain, so the recovered amplitude can
# be compared directly with the simulated one. A noise-normalised read-out would
# rescale the axis and hide the effect being measured.

rng = np.random.default_rng(0)
n_epochs, n_times = 60, 160
times = np.arange(n_times) / info["sfreq"] - 0.2
active = times >= 0.0
REG = 0.01  # light regularisation: loading of its own masks the cancellation


def recovered(rho):
    """Return (LCMV, ReciPSIICOS) recovered RMS amplitude, as a fraction of truth."""
    phi = np.arccos(rho)
    s = np.zeros((2, n_times))
    s[0, active] = np.cos(2 * np.pi * 10 * times[active])
    s[1, active] = np.cos(2 * np.pi * 10 * times[active] + phi)
    amp = 2e-11 / np.abs(gain[:, sources]).max()
    signal = amp * (gain[:, sources] @ s)
    data = np.stack(
        [
            signal + 0.02 * 2e-11 * rng.standard_normal(signal.shape)
            for _ in range(n_epochs)
        ]
    )
    epochs = mne.EpochsArray(
        data, info.copy(), tmin=times[0], baseline=None, verbose=False
    )
    data_cov = mne.compute_covariance(epochs, tmin=0.0, method="shrunk", verbose=False)
    noise_cov = mne.compute_covariance(
        epochs, tmin=None, tmax=0.0, method="shrunk", verbose=False
    )
    evoked = epochs.average()
    truth = amp / np.sqrt(2)  # RMS of a unit-amplitude cosine

    lcmv = make_lcmv(
        info,
        fwd,
        data_cov,
        reg=REG,
        noise_cov=noise_cov,
        pick_ori=None,
        weight_norm=None,
    )
    recip = make_recipsiicos_lcmv(
        info,
        fwd,
        data_cov,
        rank=k_opt,
        method="whitened",
        noise_cov=noise_cov,
        weight_norm=None,
        reg=REG,
    )
    out = []
    for filters in (lcmv, recip):
        tc = apply_lcmv(evoked, filters).data[sources][:, active]
        out.append(float(np.mean(np.sqrt((tc**2).mean(axis=1)) / truth)))
    return out[0], out[1], data_cov, noise_cov


rhos = np.array([0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99])
lcmv_amp, recip_amp = [], []
for rho in rhos:
    a, b, data_cov, noise_cov = recovered(rho)
    lcmv_amp.append(a)
    recip_amp.append(b)
    print(f"rho = {rho:4.2f}:  LCMV {a:.3f}   ReciPSIICOS {b:.3f}   ({b / a:.2f}x)")

# %%
# Main result
# -----------
# LCMV loses most of the amplitude by :math:`\rho = 0.9` and nearly all of it by
# :math:`\rho = 0.99`, following the analytic :math:`\sqrt{1-\rho^2}`.
# ReciPSIICOS stays at the simulated amplitude over the whole range, because its
# covariance no longer contains the cross-term that the filter would have used.

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(
    rhos,
    np.sqrt(1 - rhos**2),
    color="#111111",
    ls=":",
    lw=1.6,
    label=r"$\sqrt{1-\rho^2}$",
)
ax.plot(rhos, lcmv_amp, "o-", color="C0", ms=7, label="LCMV")
ax.plot(rhos, recip_amp, "o-", color="C3", ms=7, label="ReciPSIICOS")
ax.axhline(1.0, color="k", lw=0.6)
ax.set(
    xlabel=r"source correlation $\rho$",
    ylabel="recovered amplitude / true amplitude",
    ylim=(0, 1.2),
)
ax.set_title("ReciPSIICOS holds the amplitude that LCMV cancels away", loc="left")
ax.legend(loc="lower left")
fig.tight_layout()

# %%
# Sensitivity to the rank
# -----------------------
# Over the valid ranks the result depends little on the rank. The upper end of the
# range needs more care, and the amplitude measure cannot show why.
#
# The upper bound is strict. Once the rank reaches the rank of the power Gram
# matrix, which is the number of independent source topographies the forward
# model supports, the whitened projector removes the whole power subspace and the
# modified covariance is exactly zero. The implementation warns when a requested
# rank exceeds this bound. The recovered amplitude cannot detect it. A unit-gain
# filter satisfies :math:`w^T g = 1` at the location it is aimed at, whatever
# covariance it was built from, so above the bound it still reports about one
# while the filter carries no information. The sweep below therefore also reports
# the share of the whole power map that falls on the two true sources, which has
# no such floor and does fall.
#
# The sweep is computed at :math:`\rho = 0.95`.

rho_fixed = 0.95
phi = np.arccos(rho_fixed)
s = np.zeros((2, n_times))
s[0, active] = np.cos(2 * np.pi * 10 * times[active])
s[1, active] = np.cos(2 * np.pi * 10 * times[active] + phi)
amp = 2e-11 / np.abs(gain[:, sources]).max()
signal = amp * (gain[:, sources] @ s)
data = np.stack(
    [signal + 0.02 * 2e-11 * rng.standard_normal(signal.shape) for _ in range(n_epochs)]
)
epochs = mne.EpochsArray(data, info.copy(), tmin=times[0], baseline=None, verbose=False)
data_cov = mne.compute_covariance(epochs, tmin=0.0, method="shrunk", verbose=False)
noise_cov = mne.compute_covariance(
    epochs, tmin=None, tmax=0.0, method="shrunk", verbose=False
)
evoked = epochs.average()
truth = amp / np.sqrt(2)

# Where the projector annihilates the covariance: the rank at which the
# power-retention curve reaches zero, because past that point there is no power
# subspace left to remove. This is a property of the forward model rather than
# of the data, and it is the same bound the library warns against.
_zero = np.flatnonzero(p_pwr <= 1e-12)
annihilation = int(ranks[_zero[0]]) if _zero.size else int(ranks[-1]) + 1
print(f"the whitened projector annihilates the covariance from rank {annihilation}")

test_ranks = sorted({max(1, k_opt // 8), k_opt // 3, k_opt, 2 * k_opt, 4 * k_opt})
rank_amp, rank_share = [], []
for rk in test_ranks:
    filters = make_recipsiicos_lcmv(
        info,
        fwd,
        data_cov,
        rank=int(rk),
        method="whitened",
        noise_cov=noise_cov,
        weight_norm=None,
        reg=REG,
    )
    tc = apply_lcmv(evoked, filters).data[sources][:, active]
    rank_amp.append(float(np.mean(np.sqrt((tc**2).mean(axis=1)) / truth)))
    power = apply_lcmv_cov(data_cov, filters).data.ravel()
    rank_share.append(float(power[sources].sum() / power.sum()))
    print(
        f"rank {int(rk):4d}: recovered {rank_amp[-1]:.3f}, "
        f"power share at true sources {rank_share[-1]:.4f}"
        f"{'   (past the bound)' if rk >= annihilation else ''}"
    )

lcmv_ref = lcmv_amp[list(rhos).index(0.95)]
valid = [rk < annihilation for rk in test_ranks]


def _split(series, keep):
    """Ranks and values on one side of the annihilation bound."""
    sel = [i for i, v in enumerate(valid) if v == keep]
    return [test_ranks[i] for i in sel], [series[i] for i in sel]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
for ax, series, ylabel, ref in (
    (ax1, rank_amp, "recovered amplitude / true", lcmv_ref),
    (ax2, rank_share, "share of map power at true sources", None),
):
    ax.axvspan(annihilation, max(test_ranks) * 1.4, color="0.88", lw=0, zorder=0)
    ax.semilogx(*_split(series, True), "o-", color="C3", ms=7, label="ReciPSIICOS")
    ax.semilogx(
        *_split(series, False),
        "o",
        mfc="none",
        mec="0.35",
        ms=8,
        label="covariance annihilated",
    )
    ax.axvline(k_opt, color="k", ls="--", lw=1.2, label=f"$K^*$ = {k_opt}")
    if ref is not None:
        ax.axhline(ref, color="C0", ls="--", lw=1.2, label="LCMV")
    ax.set(xlabel="projection rank $K$", ylabel=ylabel)
    ax.set_xlim(min(test_ranks) * 0.7, max(test_ranks) * 1.4)
    # Tick the ranks that were actually tested, and nothing else. A log axis
    # spanning well under two decades gets labelled minor ticks by default, and
    # those labels overprinted one another across the decade the tested ranks
    # sit in, leaving the axis unreadable exactly where it is read.
    ax.set_xticks(list(test_ranks))
    ax.set_xticklabels([str(int(r)) for r in test_ranks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
ax1.set_ylim(0, 1.3)
ax2.set_ylim(0, None)
ax1.set_title("what the amplitude metric shows", loc="left", fontsize=10)
ax2.set_title("what it cannot show", loc="left", fontsize=10)
# Centre left. The LCMV reference sits at about 0.31 and the data ride near 1.0,
# so the lower left, where the legend was, is exactly the height that line
# crosses, and it was drawn through the legend text. The band between them is
# empty in both panels.
ax1.legend(loc="center left", fontsize=8)
fig.suptitle(
    rf"Rank sensitivity at $\rho$ = {rho_fixed}, with the invalid range shaded",
    x=0.008,
    ha="left",
)

# %%
# The shaded band marks invalid ranks and is not part of the plateau. Over the
# ranks below the bound, :math:`K^*/8` to :math:`K^*`, the recovered amplitude stays
# between 0.95 and 1.02 (0.97, 0.96 and 1.02 at the three points), while LCMV on
# the same data gives 0.31. In this configuration the two methods are separated by
# whether the projection is applied, and not by the choice of rank.
#
# Two of the three ranks produce a warning. Both points below :math:`K^*` trigger
# the negative-eigenvalue diagnostic of Eq. 24 during the run, at 24.1 and 21.0
# per cent against a limit of 20 per cent, while :math:`K^*` does not. As the
# warning itself says, a large negative-eigenvalue share is expected in the
# conditions the method is designed for and is not on its own a reason to change
# the rank. It will still appear in the console when the example is run.
#
# Above the bound the amplitude continues to rise and reaches 1.08 at
# :math:`4K^*`, the highest value in the sweep, although the covariance behind it
# is zero to within round-off error. The power share in the right-hand panel falls
# from about 0.15 to 0.006 and 0.004 at the same two points. This should be read
# as a fall of an order of magnitude or more and not as the exact factors of
# twenty-five and thirty-five obtained here. Above the bound the modified
# covariance is about 5e-15 of the original, so what remains is round-off and the
# exact ratio varies from one draw to the next. The left-hand panel alone would
# not have shown this failure.
#
# The modified covariance
# -----------------------
# :func:`~advance_beamlab.make_recipsiicos_cov` returns the cleaned sensor
# covariance directly, for inspection or for use with other tools. It is the
# object that ``make_recipsiicos_lcmv`` builds internally, mapped back to sensor
# space.

clean_cov = make_recipsiicos_cov(
    data_cov, fwd, info, rank=k_opt, method="whitened", noise_cov=noise_cov
)
ev_raw = np.linalg.eigvalsh(data_cov.data)[::-1]
ev_clean = np.linalg.eigvalsh(clean_cov.data)[::-1]
keep = int((ev_clean > 1e-12 * ev_clean.max()).sum())
print(f"cleaned covariance rank: {keep} of {len(ev_clean)} sensor dimensions")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.semilogy(ev_raw / ev_raw.max(), color="C0", label="data covariance")
ax.semilogy(
    np.clip(ev_clean / ev_clean.max(), 1e-18, None), color="C3", label="ReciPSIICOS"
)
ax.set(xlabel="eigenvalue index", ylabel="normalised eigenvalue")
ax.set_title(
    "The projection lives in the reduced virtual-sensor space, so the "
    "cleaned covariance is low rank",
    loc="left",
    fontsize=10,
)
ax.legend(loc="lower left")
fig.tight_layout()

# sphinx_gallery_thumbnail_number = 2
