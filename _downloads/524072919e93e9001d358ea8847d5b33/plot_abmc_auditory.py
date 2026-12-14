"""
.. _ex-abmc-auditory:

=================================================
ABMC on a real recording and the limits it shows
=================================================

The other ABMC examples in this package are simulations, in which a method meets
its own assumptions by design. This example runs ABMC :footcite:`Shirani2024` on
real MEG, the auditory response of the MNE ``sample`` dataset, and reports the
result whether it favours the method or not.

The cases in the paper are epileptic spikes and delayed responses to single
pulse electrical stimulation. The ``sample`` dataset contains neither, but a
single-trial auditory evoked response poses the same kind of problem: a short
transient with a reproducible shape, known from the average, that carries a
small share of the variance of the trial. ABMC was designed for this situation.

There is no ground truth for real data, so the criterion has to be set in
advance and not judged by eye. Here it is anatomical. The primary auditory
cortex is the transverse temporal (Heschl's) gyrus, and both methods are scored
by the distance from their peak to the nearest grid point inside that label. The
comparison is with :func:`mne.beamformer.make_lcmv` on the same data.

The numbers below give the following result. On a single trial ABMC is worse
than LCMV and very variable, with a median of 32 mm over eight separate trials
and a range of 5 to 46 mm, against 11 mm for LCMV. From two trials upwards its
median is never worse than that of LCMV, but it is not always better either, at
9 mm with two trials, 11 mm with four, 9 mm with eight and 7 mm with sixteen.
The four-trial point lies on the LCMV line and not below it. The spread narrows
sharply between one and two trials (the range over blocks falls from 40.4 mm to
15.7 mm) and after that only slowly and not monotonically, with 13.2 mm at four
trials, 8.5 at eight and 9.3 at sixteen. The method therefore works on this
recording, but not at the signal-to-noise ratio of a single trial.

The comparison is deliberately unfair to ABMC. LCMV is given the whole
recording of 72 epochs, while ABMC is given between one and sixteen trials, and
ABMC still equals or improves on LCMV from two trials upwards. The figure legend
states this difference. In the other direction, the template and the noise
covariance of ABMC are both computed from all 72 epochs, and only the segment
being localised is short.
"""
# Authors: Sepehr Shirani <sepehrshirani@gmail.com>, <s.shirani@ucl.ac.uk>
#          Muzhi Wang <muzhi.wang@ucl.ac.uk>
#          Jade Serfaty <jade.serfaty.17@ucl.ac.uk>
# License: BSD-3-Clause

# %%

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.beamformer import apply_lcmv_cov, make_lcmv

from advance_beamlab import make_abmc

data_path = mne.datasets.sample.data_path()
subjects_dir = data_path / "subjects"
meg_dir = data_path / "MEG" / "sample"

# %%
# Only the gradiometers are used, so all channels have the same units and
# whitening across sensor types does not need to be discussed here (the MCMV
# auditory example covers it). The 2 Hz high-pass filter removes the drift that
# would otherwise dominate the variance of a single trial.

raw = mne.io.read_raw_fif(meg_dir / "sample_audvis_filt-0-40_raw.fif", preload=True)
raw.pick("grad").filter(2, 40)
events = mne.read_events(meg_dir / "sample_audvis_filt-0-40_raw-eve.fif")
epochs = mne.Epochs(
    raw, events, {"aud_l": 1}, tmin=-0.2, tmax=0.5, baseline=(None, 0), preload=True
)
evoked = epochs.average()

fwd = mne.read_forward_solution(meg_dir / "sample_audvis-meg-oct-6-fwd.fif")
fwd = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=True)
fwd = mne.pick_channels_forward(fwd, epochs.ch_names, ordered=True)
source_rr = fwd["source_rr"]

# %%
# The scoring target is fixed before either method is run. It is the set of grid
# points inside the transverse temporal label of either hemisphere.

labels = [
    label
    for label in mne.read_labels_from_annot(
        "sample", "aparc", subjects_dir=subjects_dir
    )
    if "transversetemporal" in label.name
]
# Score against the label surface, not against the decimated grid points that
# happen to fall inside it. The grid is spaced at roughly 3.4 mm, so scoring
# against the 42 grid points rather than the 1503 label vertices inflates every
# distance by up to 3.5 mm on numbers whose whole range is a centimetre.
auditory_rr = np.vstack(
    [
        src_hemi["rr"][label.vertices]
        for hemi, src_hemi in zip(("lh", "rh"), fwd["src"], strict=True)
        for label in labels
        if label.hemi == hemi
    ]
)


def distance_to_auditory(index):
    """Millimetres from a grid point to the nearest point of Heschl's gyrus."""
    return np.linalg.norm(auditory_rr - source_rr[index], axis=1).min() * 1000


print(f"label vertices defining Heschl's gyrus: {len(auditory_rr)}")

# %%
# The template is the dominant temporal component of the average. This is what an
# experimenter has in practice, a prototype of the waveform and not a copy of the
# trial being localised.

noise_cov = mne.compute_covariance(epochs, tmax=0.0, method="shrunk")
data_cov = mne.compute_covariance(epochs, tmin=0.0, method="shrunk")

_, _, vt = np.linalg.svd(evoked.data, full_matrices=False)
template = vt[0] / np.abs(vt[0]).max()

filters = make_lcmv(
    epochs.info,
    fwd,
    data_cov,
    reg=0.05,
    noise_cov=noise_cov,
    weight_norm="unit-noise-gain",
)
lcmv_peak = int(np.argmax(apply_lcmv_cov(data_cov, filters).data.ravel()))
lcmv_error = distance_to_auditory(lcmv_peak)
print(f"LCMV peak: {lcmv_error:.0f} mm from Heschl's gyrus")

# %%
# ABMC is then run for an increasing number of averaged trials. Averaging raises
# the signal-to-noise ratio and also the share of the variance carried by the
# response, so along the sweep the problem becomes easier and the recording
# moves out of the conditions for which ABMC is designed.
#
# Every level is scored on several separate blocks of trials and not only on the
# first block. Scored on the first single trial, this recording gives 5.1 mm,
# which is the sixth best of the 72 single trials. The median single trial gives
# 20 mm, and only 26 per cent of the single trials do better than LCMV. A single
# block would have given a value six times better than the eight-block median
# below.

trials = epochs.get_data()
n_blocks = 8
rows = []
for n_avg in (1, 2, 4, 8, 16):
    usable = min(n_blocks, len(trials) // n_avg)
    errors, shares = [], []
    for b in range(usable):
        segment = trials[b * n_avg : (b + 1) * n_avg].mean(0)
        shares.append(np.var(evoked.data) / np.var(segment))
        result = make_abmc(
            epochs.info, fwd, segment, template, noise_cov=noise_cov, P="auto"
        )
        errors.append(
            distance_to_auditory(int(np.argmax(np.abs(result.template_match))))
        )
    errors = np.array(errors)
    rows.append(
        (n_avg, np.mean(shares) * 100, np.median(errors), errors.min(), errors.max())
    )
    print(
        f"  n_avg={n_avg:2d} ({usable} blocks)  variance share "
        f"{np.mean(shares) * 100:5.1f}%  ABMC median {np.median(errors):5.1f} mm "
        f"[{errors.min():.1f}, {errors.max():.1f}]"
    )

# %%
# The single-trial point matters most, because it is the condition the method is
# designed for, and it is where the method does worse. Its median is 32 mm against
# 11 mm for LCMV, and its range is 5 mm to 46 mm, so a single trial of this
# recording settles almost nothing. From two trials upwards the medians are 9.0,
# 11.1, 9.0 and 6.8 mm against 11.2 mm for LCMV, which is better at two, eight and
# sixteen trials and level at four. The four-trial value shows how small the
# differences between these numbers are, with eight blocks of a 72-epoch
# recording on a grid with 3.4 mm spacing.
#
# This is also why the sweep is scored on eight separate blocks. Scored on the
# first single trial alone the result is 5.1 mm, which would suggest that ABMC
# halves the LCMV error in the hardest setting. That trial is the sixth best of the
# 72.
#
# In an earlier version, before the automatic selection of ``P`` rejected values
# above ``critical_p``, this recording gave 53 mm at a single trial. The plateau
# rule had chosen the degenerate limit of large ``P``, which is a fixed point and
# therefore appears stable while it localises poorly. ``critical_p`` lies between
# 1.2 and 1.5 over the blocks of this sweep, and is about 1.4 at a single trial,
# so the limit has a real effect on this dataset.

n_avg, shares, errors, lo, hi = map(np.array, zip(*rows, strict=True))

# Colours follow the convention the other ABMC example sets: C0 is the
# established method, C3 the one being introduced.
fig, ax = plt.subplots(figsize=(7.2, 4), constrained_layout=True)
ax.fill_between(n_avg, lo, hi, color="C3", alpha=0.18, lw=0, label="ABMC, block range")
ax.plot(n_avg, errors, "o-", color="C3", label="ABMC, median over blocks")
ax.axhline(
    lcmv_error,
    color="C0",
    ls="--",
    label=f"LCMV, whole recording ({lcmv_error:.0f} mm)",
)
ax.set(
    xlabel="trials averaged",
    ylabel="distance from Heschl's gyrus (mm)",
    xscale="log",
    title="ABMC on real MEG, scored against auditory cortex",
)
ax.set_xticks(n_avg)
ax.set_xticklabels(n_avg)
for x, y, s in zip(n_avg, errors, shares, strict=True):
    ax.annotate(
        f"{s:.0f}%",
        (x, y),
        textcoords="offset points",
        # Below the marker, not above it. The LCMV reference sits at about
        # 11 mm and the ABMC medians from two trials on run between 7 and 11,
        # the four-trial one landing on the reference itself, so a label eight
        # points above a marker landed on the line and was struck through by it.
        xytext=(0, -12),
        ha="center",
        va="top",
        fontsize=9,
        color="0.35",
    )
ax.legend()

# %%
# The percentages next to the points are the share of the variance of the segment
# carried by the evoked response. Even the single-trial point, at about 5 per
# cent, is above the 0.14 to 1.05 per cent of the simulation example, so this
# recording does not reach the low-variance conditions for which the method is
# designed. None of the datasets distributed with MNE-Python would, since none
# contains epileptiform spikes. The simulation is where ABMC is tested against a
# known answer. This example applies it to a real recording and finds the limit,
# which is two trials of these data and not one.
#
# References
# ----------
# .. footbibliography::
