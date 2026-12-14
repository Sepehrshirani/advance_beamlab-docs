r"""
.. _ex-mcmv-simulation:

======================================================
MCMV versus LCMV for correlated sources: a simulation
======================================================

Two sources with correlated time courses are the standard failure case of the
LCMV beamformer. LCMV minimises the output power under a unit-gain constraint,
so a second source correlated with the target allows the filter to place a null
that cancels the target itself. The recovered amplitude of a source falls by a
factor of :math:`\sqrt{1 - \rho^2}` (its power by :math:`1 - \rho^2`) as its
correlation :math:`\rho` with the other source approaches one. At
:math:`\rho = 0.95` more than 90% of the power is lost.

The multi-source (MCMV) beamformer constrains both sources in one set of filters.
Each filter passes its own source with unit gain and places an exact null on the
other constrained source (Moiseev et al., 2011, Eq. 5). LCMV has no such null,
and in MCMV it is imposed by construction and not estimated from the data. MCMV
therefore recovers the full amplitude at any correlation.

The cancellation does not require the sources to be close together. It is caused
by the temporal correlation and not by overlap of the lead fields. The two
sources below are 8 cm apart, and the example prints the normalised inner product
of their lead fields, which shows that the cancellation is severe at a
separation where the two topographies are far from identical. The effect is also
an idealised one, seen at high SNR. Sensor noise and regularisation of the
covariance both move the recovered amplitude back towards its true value, which
is why the effect is large in a clean simulation and small in a regularised
real recording of moderately correlated sources.

An EEG sphere model with a fixed-orientation forward is used, so no dataset has
to be downloaded. A pair of sources with a set correlation is simulated, and each
source is reconstructed with a standard LCMV and with MCMV. The cancellation is
seen only in the physical source amplitude, so both beamformers use unit-gain
weights (``weight_norm=None`` for :func:`~mne.beamformer.make_lcmv` and
``"unit-gain"`` for :func:`~advance_beamlab.make_mcmv`). A noise-normalised
read-out would rescale the axis and hide the difference.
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

from advance_beamlab import apply_mcmv, make_mcmv

# %%
# The EEG forward model uses a standard 10-20 montage on a single-shell sphere
# and is converted to fixed orientation. Both beamformers then use the same,
# known orientation, so any difference between them comes from the constraint
# and not from an orientation search.
#
# ``pick_ori="max-power"`` does not avoid the cancellation. On this fixture it
# agrees with the fixed orientation to within noise, with a ratio of 1.00 at
# every correlation from 0.5 to 0.99, and both fall together as the correlation
# rises.
#
# This agreement alone does not prove the point. The volume grid gives every
# source the same normal, and the sources are simulated along that direction, so
# the fixed orientation is already the true one and ``max-power`` has nothing to
# find. A fixture built this way cannot test an orientation search. The reason
# is structural. Optimising the orientation of one source cannot undo a
# cancellation that comes from the other source in the same filter.

montage = mne.channels.make_standard_montage("standard_1020")
ch_names = list(dict.fromkeys(montage.ch_names))
info = mne.create_info(ch_names, sfreq=200.0, ch_types="eeg")
info.set_montage(montage)

sphere = mne.make_sphere_model("auto", "auto", info)
src = mne.setup_volume_source_space(sphere=sphere, pos=15.0)
fwd = mne.make_forward_solution(
    info, trans=None, src=src, bem=sphere, eeg=True, meg=False
)
fwd = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=False)

leadfield = fwd["sol"]["data"]  # (n_channels, n_sources), one column per source
source_rr = fwd["source_rr"]
n_channels = len(ch_names)

# %%
# Two sources about 8 cm apart are chosen. Each is simulated along the fixed
# orientation of the forward model, that is, with its lead field column, so the
# simulated topography and the beamformer's model of it are identical.

center = int(np.argmin(np.linalg.norm(source_rr - source_rr.mean(0), axis=1)))
dist_cm = np.linalg.norm(source_rr - source_rr[center], axis=1) * 100
partner = int(np.argmin(np.abs(dist_cm - 8.0)))
sources = [center, partner]

g0, g1 = leadfield[:, center], leadfield[:, partner]
overlap = abs((g0 @ g1) / (np.linalg.norm(g0) * np.linalg.norm(g1)))
print(
    f"source separation: {dist_cm[partner]:.1f} cm   |leadfield overlap|: {overlap:.2f}"
)
# The overlap is the cosine of the angle between the two topographies, 0 for
# fully distinguishable sensor patterns and 1 for identical ones. The value
# printed above is well below 1, so the cancellation shown below does not come
# from the two sources being hard to separate spatially. It comes from the
# correlation of their time courses, which the sweep varies.

# %%
# The function below simulates one epoched dataset for a given correlation and
# returns the amplitude of the first source recovered by each beamformer. The two
# source time courses are 10 Hz oscillations shifted in phase by
# :math:`\varphi = \arccos\rho`, so their correlation is exactly :math:`\rho`.
# The trial noise keeps the covariances well conditioned, and a pre-stimulus
# baseline gives the noise covariance.

rng = np.random.default_rng(0)
sfreq, n_times, tmin = 200.0, 160, -0.2
times = np.arange(n_times) / sfreq + tmin
active = times >= 0.0
f0, n_epochs, noise = 10.0, 60, 0.05


def recovered_amplitudes(rho):
    """Return (LCMV, MCMV) recovered RMS amplitude of the first source."""
    phi = np.arccos(rho)
    s0 = np.zeros(n_times)
    s1 = np.zeros(n_times)
    s0[active] = np.sin(2 * np.pi * f0 * times[active])
    s1[active] = np.sin(2 * np.pi * f0 * times[active] + phi)  # corr(s0, s1) = rho

    scale = noise * np.abs(g0).max()
    data = np.stack(
        [
            np.outer(g0, s0)
            + np.outer(g1, s1)
            + scale * rng.standard_normal((n_channels, n_times))
            for _ in range(n_epochs)
        ]
    )
    epochs = mne.EpochsArray(data, info, tmin=tmin, baseline=(None, 0.0), verbose=False)
    epochs.set_eeg_reference("average", projection=True, verbose=False)
    evoked = epochs.average()

    data_cov = mne.compute_covariance(
        epochs, tmin=0.0, tmax=None, method="shrunk", verbose=False
    )
    noise_cov = mne.compute_covariance(
        epochs, tmin=None, tmax=0.0, method="shrunk", verbose=False
    )

    lcmv = make_lcmv(
        evoked.info,
        fwd,
        data_cov,
        reg=0.02,
        noise_cov=noise_cov,
        pick_ori=None,
        weight_norm=None,  # scalar, unit-gain: reads out true amplitude
    )
    rec_lcmv = apply_lcmv(evoked, lcmv).data[center, active]

    mcmv = make_mcmv(
        evoked.info,
        fwd,
        data_cov,
        sources=sources,
        noise_cov=noise_cov,
        weight_norm="unit-gain",
    )
    rec_mcmv = apply_mcmv(evoked, mcmv)[0, active]

    return float(np.sqrt(np.mean(rec_lcmv**2))), float(np.sqrt(np.mean(rec_mcmv**2)))


# %%
# The correlation is swept, and each beamformer is normalised to its own
# amplitude at :math:`\rho = 0`. Both curves then start at 1, and the gap
# between them is the cancellation.

rhos = np.array([0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99])
lcmv_amp, mcmv_amp = np.array([recovered_amplitudes(r) for r in rhos]).T
lcmv_rel = lcmv_amp / lcmv_amp[0]
mcmv_rel = mcmv_amp / mcmv_amp[0]

fig, ax = plt.subplots(constrained_layout=True)
ax.plot(rhos, mcmv_rel, "o-", color="C3", label="MCMV (joint)")
ax.plot(rhos, lcmv_rel, "o-", color="C0", label="LCMV (per-source)")
ax.plot(rhos, np.sqrt(1 - rhos**2), "k--", lw=1, label=r"ideal $\sqrt{1-\rho^2}$")
ax.set(
    xlabel=r"source correlation $\rho$",
    ylabel="recovered amplitude (relative to $\\rho=0$)",
    title="LCMV cancels correlated sources; MCMV does not",
    ylim=(0, 1.15),
)
ax.legend()

# %%
# The LCMV curve follows the analytic :math:`\sqrt{1-\rho^2}` while MCMV stays at
# one. The reconstructed time courses at one high correlation show what this
# means for a waveform. The LCMV estimate is strongly attenuated, and MCMV
# recovers the simulated oscillation.

rho_demo = 0.95
phi = np.arccos(rho_demo)
s0 = np.zeros(n_times)
s1 = np.zeros(n_times)
s0[active] = np.sin(2 * np.pi * f0 * times[active])
s1[active] = np.sin(2 * np.pi * f0 * times[active] + phi)
scale = noise * np.abs(g0).max()
data = np.stack(
    [
        np.outer(g0, s0)
        + np.outer(g1, s1)
        + scale * rng.standard_normal((n_channels, n_times))
        for _ in range(n_epochs)
    ]
)
epochs = mne.EpochsArray(data, info, tmin=tmin, baseline=(None, 0.0), verbose=False)
epochs.set_eeg_reference("average", projection=True, verbose=False)
evoked = epochs.average()
data_cov = mne.compute_covariance(
    epochs, tmin=0.0, tmax=None, method="shrunk", verbose=False
)
noise_cov = mne.compute_covariance(
    epochs, tmin=None, tmax=0.0, method="shrunk", verbose=False
)

# %%
# Before the waveforms are compared, a spatial check confirms that both
# beamformers are aimed at the right locations. An LCMV power map over the whole
# grid (the standard unit-noise-gain power beamformer) should peak at the two
# simulated sources. Both lie at x = 0, so the map is projected onto the sagittal
# (y, z) plane.

lcmv_grid = make_lcmv(
    evoked.info,
    fwd,
    data_cov,
    reg=0.02,
    noise_cov=noise_cov,
    pick_ori=None,
    weight_norm="unit-noise-gain",
)
power = apply_lcmv_cov(data_cov, lcmv_grid).data[:, 0]

rr_mm = source_rr * 1e3
order = np.argsort(power)  # draw faint sources first so the peaks sit on top
fig, ax = plt.subplots(constrained_layout=True)
# "magma" rather than "hot": both run dark-to-bright, so the map reads the same
# way, but magma is perceptually uniform. In "hot" the step from red to yellow
# covers far more apparent brightness than the step from black to red, so equal
# differences in power do not look equal, and its red-to-yellow span is the
# range a red-green colour deficiency compresses hardest.
# A hairline edge in mid-grey, which holds its own against either page colour.
# Without it the top of the map (a near-white cream) is invisible against a
# white ground, so the two peaks, the whole point of the figure, disappear in
# light mode. "hot" had the same failing, its top being white outright.
sctr = ax.scatter(
    rr_mm[order, 1],
    rr_mm[order, 2],
    c=power[order],
    cmap="magma",
    s=35,
    edgecolors="#7a7a7a",
    linewidths=0.3,
)
ax.scatter(
    rr_mm[sources, 1],
    rr_mm[sources, 2],
    s=170,
    facecolors="none",
    edgecolors="tab:cyan",
    linewidths=2,
    label="injected sources",
)
fig.colorbar(sctr, ax=ax, label="LCMV power (unit-noise-gain)")
ax.set(
    xlabel="y (mm)",
    ylabel="z (mm)",
    aspect="equal",
    title=f"LCMV power localises both sources ($\\rho = {rho_demo}$)",
)
ax.legend(loc="upper right")

# %%
# The reconstructed waveforms are now compared with the ground truth. Both
# beamformers use unit gain, so their output is on the same scale as the
# simulated signal and the true source can be overlaid directly. Recovery is
# measured in two ways, by the peak amplitude (whether the source keeps its size)
# and by the correlation with the true time course (whether it keeps its
# shape).

lcmv = make_lcmv(
    evoked.info,
    fwd,
    data_cov,
    reg=0.02,
    noise_cov=noise_cov,
    pick_ori=None,
    weight_norm=None,
)
mcmv = make_mcmv(
    evoked.info,
    fwd,
    data_cov,
    sources=sources,
    noise_cov=noise_cov,
    weight_norm="unit-gain",
)
rec_lcmv = apply_lcmv(evoked, lcmv).data[center]
rec_mcmv = apply_mcmv(evoked, mcmv)[0]

truth = s0  # the injected source-0 waveform
fidelity_lcmv = np.corrcoef(rec_lcmv[active], truth[active])[0, 1]
fidelity_mcmv = np.corrcoef(rec_mcmv[active], truth[active])[0, 1]
peak_lcmv = np.abs(rec_lcmv[active]).max()
peak_mcmv = np.abs(rec_mcmv[active]).max()

fig, ax = plt.subplots(constrained_layout=True, figsize=(7.5, 4))
ax.plot(times * 1e3, truth, color="0.6", lw=3, label="ground truth")
ax.plot(
    times * 1e3,
    rec_mcmv,
    color="C3",
    label=f"MCMV: peak {peak_mcmv:.2f}, fidelity {fidelity_mcmv:.2f}",
)
ax.plot(
    times * 1e3,
    rec_lcmv,
    color="C0",
    label=f"LCMV: peak {peak_lcmv:.2f}, fidelity {fidelity_lcmv:.2f}",
)
ax.axvline(0, color="k", lw=0.5)
ax.set(
    xlabel="time (ms)",
    ylabel="source amplitude (a.u.)",
    title=f"Recovery of the true source (peak 1.0) at $\\rho = {rho_demo}$",
)
# "best", not a fixed corner. Pinned to the upper right the legend sat exactly
# where the MCMV trace peaks, so the text was struck through by the curve it was
# labelling. With "best", matplotlib places it where it overlaps the data least.
ax.legend(loc="best")

# sphinx_gallery_thumbnail_number = 1
