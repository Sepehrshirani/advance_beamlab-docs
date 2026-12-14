"""
.. _ex-fem-head-model:

=========================================================
Beamforming EEG on a finite-element head model
=========================================================

Every forward solution with realistic geometry that MNE-Python can compute uses
the boundary element method (BEM), with nested, closed, homogeneous surfaces for
the scalp, the outer skull and the inner skull. MNE-Python also offers an
analytic concentric-sphere model, which several other examples in this gallery
use, but it does not have a realistic geometry either. A BEM cannot represent the
cerebrospinal fluid or the openings at the orbits and the auditory meatus. For
EEG these omissions bias the forward field, because the current has to pass
through these tissues to reach the electrodes. The finite element method (FEM)
divides the whole head volume into tetrahedra, each with its own conductivity.
MNE-Python has no FEM solver.

This example uses a precomputed FEM solution. The New York Head
:footcite:`HuangEtAl2016` is a six-tissue FEM model of the ICBM152 template,
solved once at high resolution and distributed as a lead field for 231
electrodes of the 10-05 system at 74382 cortical nodes.
:func:`~advance_beamlab.read_ny_head_forward` loads it as an ordinary
:class:`mne.Forward`, which is all a beamformer needs, so
:func:`mne.beamformer.make_lcmv` and the multi-source methods of this package
run on it unchanged.

The example shows how the FEM forward differs from a BEM forward, that the
beamformers localise correctly on it, and the limit of the approach, which
applies only to EEG for a geometric and not a technical reason.

.. note::
   The model is a 678 MB download. Because of its size it is downloaded when
   first used and is not shipped with this package. Its authors' licence page
   (https://www.parralab.org/nyhead/license) permits use, copying,
   modification and distribution provided the copyright notice is kept, while
   their 2017 documentation states GPL v3 or later. Please cite
   :footcite:`HuangEtAl2016` in publications that use it.
"""
# Authors: Sepehr Shirani <sepehrshirani@gmail.com>, <s.shirani@ucl.ac.uk>
#          Muzhi Wang <muzhi.wang@ucl.ac.uk>
#          Jade Serfaty <jade.serfaty.17@ucl.ac.uk>
# License: BSD-3-Clause

# %%

import matplotlib.pyplot as plt
import mne
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from mne.beamformer import apply_lcmv_cov, make_lcmv

from advance_beamlab import (
    apply_mcmv,
    fetch_ny_head,
    make_mcmv,
    make_ny_head_info,
    ny_head_montage,
    ny_head_picks,
    ny_head_plot_indices,
    ny_head_scalp,
    read_ny_head_forward,
    scan_mcmv,
)

# %%
# The FEM forward
# ---------------
# ``resolution`` selects one of the cortical meshes of the model. ``'2K'``,
# ``'5K'``, ``'10K'`` and ``'75K'`` are nested, so each of them is a subsample of
# the next finer one. ``'1K'`` is outside this chain: it is a subset of ``'10K'``,
# but only half of its vertices are in ``'2K'``. 5K is sufficient for EEG, whose
# spatial resolution is much coarser than the mesh.

# ``read_ny_head_forward`` fetches the model on first use. Call
# :func:`~advance_beamlab.fetch_ny_head` yourself to control where it is cached,
# or to download it ahead of time on a machine that will later be offline.
print(f"model cached at: {fetch_ny_head()}")

fwd = read_ny_head_forward(resolution="5K", orientation="normal")
info = make_ny_head_info(sfreq=250.0)
print(fwd)

# %%
# The lead field is supplied in common average reference, so its rank is one less
# than the number of electrodes, and so is the rank of any data generated from
# it. This follows from the average reference and is not an error to be removed
# by regularisation. Every beamformer here handles it with
# :func:`mne.compute_rank` and does not invert a singular matrix.

gain = fwd["sol"]["data"]
print(
    f"electrodes: {fwd['nchan']}, rank of the lead field: {np.linalg.matrix_rank(gain)}"
)

# %%
# What the FEM changes
# --------------------
# The relevant comparison is with the model that MNE would otherwise use. A
# three-layer BEM forward is built on ``fsaverage`` for the same 231 electrodes
# and dipoles normal to the cortex, and the gain magnitudes are compared as a
# function of the depth of the source below the nearest electrode.

subjects_dir = mne.datasets.fetch_fsaverage().parent
montage = ny_head_montage()
info_bem = mne.create_info(list(montage.ch_names), 250.0, "eeg")
info_bem.set_montage(montage)

bem = mne.make_bem_solution(
    mne.make_bem_model(
        "fsaverage", ico=3, conductivity=(0.3, 0.006, 0.3), subjects_dir=subjects_dir
    )
)
src_bem = mne.setup_source_space(
    "fsaverage", spacing="ico4", subjects_dir=subjects_dir, add_dist=False
)
fwd_bem = mne.make_forward_solution(
    info_bem, trans="fsaverage", src=src_bem, bem=bem, eeg=True, meg=False
)
fwd_bem = mne.convert_forward_solution(fwd_bem, force_fixed=True, use_cps=True)
# Match the FEM convention, which is average referenced.
gain_bem = fwd_bem["sol"]["data"]
gain_bem = gain_bem - gain_bem.mean(0, keepdims=True)

# %%
# Both models are in the MNE units of V/(A m), so the curves can be compared
# directly. The FEM gains are consistently lower, by a median factor of about 1.7
# against this BEM. This factor is not the effect of the cerebrospinal fluid
# alone. It also depends on the skull conductivity set above. The same comparison
# gives 1.34 at 0.0033 S/m and 1.95 at 0.0125 S/m, on either side of the 1.67
# obtained at 0.006 S/m, and the skull conductivity of the New York Head is higher
# still. The two forward models also differ in anatomy and source space (the
# minimum distance from an electrode to a source is 11.9 mm for the FEM and
# 16.8 mm for the BEM), so the comparison cannot separate conductivity from
# anatomy, and it does not show which model is more accurate.

elec = np.array([c["loc"][:3] for c in info["chs"]])
depth_fem = np.linalg.norm(elec[:, None] - fwd["source_rr"][None], axis=2).min(0)
depth_bem = np.linalg.norm(elec[:, None] - fwd_bem["source_rr"][None], axis=2).min(0)

edges = np.arange(0.012, 0.056, 0.004)
centres, med_fem, med_bem = [], [], []
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    mf, mb = (depth_fem >= lo) & (depth_fem < hi), (depth_bem >= lo) & (depth_bem < hi)
    if mf.sum() > 20 and mb.sum() > 20:
        centres.append((lo + hi) / 2 * 1000)
        med_fem.append(np.median(np.abs(gain[:, mf])))
        med_bem.append(np.median(np.abs(gain_bem[:, mb])))

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
ax.plot(centres, med_bem, "o-", label="BEM (fsaverage, 3 layers)")
ax.plot(centres, med_fem, "s-", label="FEM (New York Head, 6 tissues)")
ax.set(
    xlabel="depth below nearest electrode (mm)",
    ylabel="median |gain|  (V / A m)",
    title="Forward gain: FEM vs BEM",
)
ax.legend()
ratio = np.array(med_bem) / np.array(med_fem)
ax2.plot(centres, ratio, "k^-")
ax2.axhline(1.0, color="0.6", lw=1)
ax2.set(
    xlabel="depth below nearest electrode (mm)",
    ylabel="BEM / FEM",
    title="BEM overestimates scalp potential",
    # Anchored just under unity rather than at zero. The quantity is a ratio
    # read against the line at one, so that line is the baseline worth showing.
    # Starting the axis at zero pushed the whole curve into the top of the panel
    # and left most of it empty, which makes a large overestimate look small.
    ylim=(min(0.95, ratio.min() * 0.95), ratio.max() * 1.05),
)

# %%
# The head model itself
# ---------------------
# Both surfaces are distributed with the model, so they can be rendered directly.
# The scalp is drawn together with the cortex, because with the cortex alone the
# montage looks like a cloud of points around and inside the brain. Every
# electrode lies on the scalp surface (a median of 4.6 mm from the nearest vertex,
# on a mesh whose edges are about 13 mm long), and the smallest distance from an
# electrode to the cortex is 11.2 mm, the thickness of scalp, skull and CSF.
#
# The points well below the brain are also real electrodes. The set includes four
# neck electrodes and a band of face and cheek positions, because the model was
# built for targeting transcranial stimulation as well as for EEG. Use ``picks``
# to restrict the forward model to the electrodes that were recorded.
#
# A source estimate on this model is shown in the same way. The source space is
# the mesh of the model and not a FreeSurfer subject, so ``stc.plot()``, which
# looks up a subject in a ``subjects_dir``, cannot be used here.

scalp_rr, scalp_tris = ny_head_scalp()


def _mesh(rr, tris):
    """Assemble a triangulation as a PyVista mesh, in millimetres."""
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    return pv.PolyData(rr * 1000.0, faces)


# ``off_screen`` per plotter, not globally: it lets ``screenshot`` render
# without opening a window, while the global setting stays on-screen for the
# ``stc.plot()`` figures elsewhere in the gallery, which need a display.
def _trim(img):
    """Crop the empty border the renderer leaves around the scene.

    A plotter sizes its viewport to the window, not to the object, so a head
    occupying a third of the frame arrives with the rest as margin. Pasted into
    an axis that margin becomes dead canvas, and the head is rendered smaller
    than the space allows for no reason. With the background transparent the
    margin is exactly the fully transparent border, so it can be measured rather
    than guessed at.
    """
    alpha = img[..., 3]
    rows = np.flatnonzero(alpha.any(axis=1))
    cols = np.flatnonzero(alpha.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return img
    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


plotter = pv.Plotter(window_size=(900, 600), off_screen=True)
plotter.add_mesh(
    _mesh(scalp_rr, scalp_tris), color="#e8d5c4", opacity=0.25, smooth_shading=True
)
for hemi in fwd["src"]:
    plotter.add_mesh(
        _mesh(hemi["rr"], hemi["tris"]), color="#c8b7a6", smooth_shading=True
    )
plotter.add_points(
    elec * 1000.0, color="#0072B2", point_size=9, render_points_as_spheres=True
)
plotter.camera_position = "yz"
plotter.camera.azimuth = 210
plotter.camera.elevation = 15
# Transparent, not the renderer's default white. The screenshot is pasted into a
# matplotlib axis and published as a PNG, so a white ground would be baked into
# the image and appear as a lit rectangle on a dark documentation page. With the
# background carried by alpha, the page shows through in whichever colour it is.
img = _trim(plotter.screenshot(transparent_background=True))
fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
ax.imshow(img)
ax.set_axis_off()

# %%
# Beamforming on it
# -----------------
# Nothing below is specific to the FEM. This is the ordinary pipeline, with
# ``fwd`` provided by the FEM reader. Two nearby sources with an almost perfect
# correlation are simulated, the case in which a single-source LCMV is expected
# to cancel.
#
# The result is not the one usually expected. On this array LCMV finds both
# sources exactly, and it is the sequential MCMV search that misses. The
# cancellation costs amplitude and not position, and the two topographies differ
# enough (their correlation is negative) for the power map to separate them.

rng = np.random.default_rng(0)
rr = fwd["source_rr"]
i1 = int(np.argmax(rr[:, 1]))
i2 = int(np.argmin(np.linalg.norm(rr - (rr[i1] + np.array([0.045, 0.0, 0.0])), axis=1)))

n_ep, n_t = 60, 250
t = np.arange(n_t) / 250.0
sources = np.zeros((n_ep, fwd["nsource"], n_t))
for e in range(n_ep):
    a = np.sin(2 * np.pi * 10 * t + rng.uniform(0, 0.2)) * 20e-9  # 20 nA m
    sources[e, i1] = a
    sources[e, i2] = 0.95 * a + 0.05 * np.sin(2 * np.pi * 10 * t + 1.0) * 20e-9

sensor = np.einsum("cs,est->ect", gain, sources)
noise = rng.standard_normal((n_ep, fwd["nchan"], n_t)) * 0.15e-6
noise -= noise.mean(1, keepdims=True)  # keep the noise average referenced too

epochs = mne.EpochsArray(sensor + noise, info, tmin=0, baseline=None)
epochs_noise = mne.EpochsArray(noise, info, tmin=0, baseline=None)
data_cov = mne.compute_covariance(epochs, method="empirical")
noise_cov = mne.compute_covariance(epochs_noise, method="empirical")
print(
    f"separation {np.linalg.norm(rr[i1] - rr[i2]) * 1000:.0f} mm, "
    f"source correlation r = {np.corrcoef(sources[0, i1], sources[0, i2])[0, 1]:.3f}, "
    f"data rank {mne.compute_rank(data_cov, info=info)}"
)

# %%
# LCMV is run first, and then the MCMV search for a pair of sources.

filters = make_lcmv(
    info, fwd, data_cov, reg=0.05, noise_cov=noise_cov, weight_norm="unit-noise-gain"
)
power = apply_lcmv_cov(data_cov, filters).data.ravel()

scan = scan_mcmv(info, fwd, data_cov, n_sources=2, noise_cov=noise_cov, reg=0.05)
print(f"MCMV found sources {scan['sources']}, pseudo-Z {np.round(scan['pseudo_z'], 1)}")

# %%
# With the pair fixed, MCMV returns the time course of each source with zero gain
# on the other. This recovers the true dipole moments, whereas a single-source
# filter would give moments reduced by mutual cancellation.

beamformer = make_mcmv(info, fwd, data_cov, [i1, i2], noise_cov=noise_cov, reg=0.05)
recovered = apply_mcmv(epochs.average(), beamformer)
# The truth quoted here is each source's injected peak in the epoch average,
# which is what a filter applied to that average can return. The second source
# is 0.95 of the first plus a five per cent component at a different phase, so
# it peaks at 19.6 nA m rather than at 19.
print(
    "recovered amplitudes: "
    f"{np.round(np.abs(recovered.data).max(1) * 1e9, 1)} nA m "
    "(simulated 20.0 and 19.6)"
)

# %%
# The LCMV power map on the FEM cortical surface, with the two simulated locations
# marked. Both are recovered, since the two simulated vertices are the two points
# of highest power out of the 5004 on the grid.

peaks = np.argsort(power)[::-1][:2]
errors = [np.linalg.norm(rr[peaks] - rr[k], axis=1).min() * 1000 for k in (i1, i2)]
print(f"LCMV peak localisation errors: {errors[0]:.1f} and {errors[1]:.1f} mm")

# Spread the estimate onto the dense mesh before drawing it. The sources live on
# the 5K mesh and the surface has 74382 vertices, so painting the values where
# they sit and leaving the rest at zero gives a field of isolated specks rather
# than a source distribution. ``ny_head_plot_indices`` returns the model's own
# nearest-source index for exactly this: each dense vertex takes the value of
# the source representing it, a median of 2.6 mm away.
dense = power[ny_head_plot_indices(resolution="5K")]
n_lh_dense = fwd["src"][0]["np"]
scalars = [dense[:n_lh_dense], dense[n_lh_dense:]]

# The colour scale decides whether this figure can back up its own caption. The
# claim is that the two simulated vertices are the two highest-power points, so
# the top of the scale has to be the map maximum. Clipping at the 99.9th
# percentile, which is roughly what ``stc.plot()`` does by default, puts six of
# the 5004 sources at or above the top of the colormap here: the two true ones
# and four spurious ones 16 to 22 mm away. All six then render the same white
# and the reader has no way to tell them apart. Against the full range the two
# true peaks are the only points above 0.64 of the scale.
#
# The bottom of the scale needs the same care. Plain ``hot`` starts at black,
# which is darker than the ``below_color`` painted on the rest of the cortex, so
# the weakest supra-threshold sources would come out less visible than the
# sub-threshold background they are supposed to stand out from. Starting the
# colormap a quarter of the way up fixes that.
lo, hi = np.percentile(power, 95), power.max()
# The upper three quarters of "inferno" rather than of "hot". The truncation is
# the point above and is unchanged, and only the base map differs. "hot" is not
# perceptually uniform (its red-to-yellow leg covers far more apparent
# brightness than its black-to-red leg, so equal differences in power do not
# look equal), and that same leg is what a red-green colour deficiency
# compresses hardest. "inferno" runs dark-to-bright like "hot", so the figure
# reads the same way, but its lightness rises linearly.
cmap = LinearSegmentedColormap.from_list(
    "inferno_upper", plt.get_cmap("inferno")(np.linspace(0.25, 1.0, 256))
)


def _render_power(mark):
    """Render the power map, optionally marking the simulated positions."""
    plotter = pv.Plotter(window_size=(800, 500), off_screen=True)
    for hemi, values in zip(fwd["src"], scalars, strict=True):
        mesh = _mesh(hemi["rr"], hemi["tris"])
        mesh["power"] = values
        plotter.add_mesh(
            mesh,
            scalars="power",
            cmap=cmap,
            clim=(lo, hi),
            below_color="#3a3226",
            smooth_shading=True,
            # The scale bar is added by matplotlib below instead. Drawn here it
            # would be rendered into the raster with black labels, which no
            # later step can recolour for a dark page.
            show_scalar_bar=False,
        )
    if mark:
        plotter.add_points(
            rr[[i1, i2]] * 1000.0,
            color="#0072B2",
            point_size=9,
            render_points_as_spheres=True,
        )
    plotter.camera_position = "xy"
    plotter.camera.elevation = 65
    img = _trim(plotter.screenshot(transparent_background=True))
    plotter.close()
    return img


# Drawn twice, because a marker on a peak is the thing that stops a reader
# checking the peak is there. Filled spheres over these two locations covered
# about 90 per cent of each peak's rendered pixels, which is most of the
# evidence for the sentence above. The left panel is that evidence, and the right
# panel says where the answer should be.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for ax, mark, title in zip(
    axes,
    (False, True),
    ("LCMV power", "the same map, simulated positions marked"),
    strict=True,
):
    ax.imshow(_render_power(mark))
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
fig.colorbar(
    plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=lo, vmax=hi)),
    ax=axes,
    label="LCMV power (unit noise gain)",
    shrink=0.85,
)

# %%
# Standard montages, and why 10-20 is not enough here
# ---------------------------------------------------
# Few recordings have 231 electrodes. :func:`~advance_beamlab.ny_head_picks`
# returns the channel names of a conventional montage, to be passed as ``picks``.
# The model has all nineteen electrodes of the 10-20 system and 67 of the 73
# named 10-10 positions. It lacks only the inferior temporal row (``F9``/``F10``,
# ``T9``/``T10``, ``TP9``/``TP10``).

for system in ("10-20", "10-10", "10-05", "all"):
    print(f"  {system:>6}: {len(ny_head_picks(system))} electrodes")

# %%
# The usual montages have a cost. When the localisation above is repeated for
# each number of electrodes with the same correlated pair, the 19-electrode array
# misses both sources, by 38.9 and 34.4 mm, while the 67-electrode 10-10 cap and
# every denser array find both exactly.
#
# The loop below does not print the intermediate counts, which are the ones a user
# has to choose between. The error does not decrease gradually. With ten random
# subsets of each size drawn from the 161 names of the 10-05 system, on the same
# source pair and noise, a subset misses one of the two sources (by more than
# 5 mm) in 8 of 10 draws at 26 and at 32 electrodes, 7 of 10 at 40, 3 of 10 at 45
# and still 4 of 10 at 50. Only from about 60 electrodes does every draw find
# both. When a miss occurs it is large, up to 45 mm. A 32-channel cap is therefore
# well below this limit, contrary to an earlier version of this text.
#
# The miss depends on the array and not on the noise. Over ten noise seeds it is
# 38.9 mm nine times and 41.7 mm once. It is also specific to correlated sources.
# A single source, and an uncorrelated pair at the same two locations, are both
# localised exactly at every electrode count, including 19.

for system in ("10-20", "10-10", "10-05"):
    picks = ny_head_picks(system)
    fwd_sub = read_ny_head_forward(resolution="5K", picks=picks)
    info_sub = mne.pick_info(info, [info["ch_names"].index(p) for p in picks])
    sensor_sub = np.einsum("cs,est->ect", fwd_sub["sol"]["data"], sources)
    noise_sub = rng.standard_normal(sensor_sub.shape) * 0.15e-6
    noise_sub -= noise_sub.mean(1, keepdims=True)
    ep_sub = mne.EpochsArray(sensor_sub + noise_sub, info_sub, tmin=0, baseline=None)
    epn_sub = mne.EpochsArray(noise_sub, info_sub, tmin=0, baseline=None)
    dc_sub = mne.compute_covariance(ep_sub, method="empirical")
    nc_sub = mne.compute_covariance(epn_sub, method="empirical")
    flt_sub = make_lcmv(
        info_sub,
        fwd_sub,
        dc_sub,
        reg=0.05,
        noise_cov=nc_sub,
        weight_norm="unit-noise-gain",
    )
    pw = apply_lcmv_cov(dc_sub, flt_sub).data.ravel()
    top = np.argsort(pw)[::-1][:2]
    err = [np.linalg.norm(rr[top] - rr[k], axis=1).min() * 1000 for k in (i1, i2)]
    print(
        f"  {system:>6} ({len(picks):3d} electrodes): peak errors "
        f"{err[0]:5.1f} and {err[1]:5.1f} mm"
    )

# %%
# The reference is the other consideration. The lead field is in common average
# reference over all 231 electrodes, and any subset breaks this. The retained
# columns differ from their own average by a median of 18 to 21 per cent of the
# column norm, and this does not improve with the size of the subset, because a
# cap covers the upper part of the array and is not an evenly distributed sample
# of it. This has no cost when the rank is handled, because the difference is the
# component that an average-reference projector removes, and
# :func:`~advance_beamlab.make_ny_head_info` provides one. Without both the
# projector and an explicit ``rank`` the localisation degrades badly.

# %%
# Why this is EEG-only
# --------------------
# A precomputed template lead field is possible for EEG but not for MEG, for a
# geometric reason. EEG electrodes are placed according to a standard layout, so
# Cz on the average head is the same position in every recording made with that
# montage, and the model needs to be solved only once. MEG sensors are fixed in a
# helmet, while the head is wherever the participant placed it, so the sensor
# positions relative to the brain differ in every session and are stored for each
# session in ``info['dev_head_t']``. There is no template MEG array to solve for,
# and an FEM forward model for MEG has to be computed for the individual anatomy
# and the head position of that session.
#
# The cost of this limit is small. The tissues that a BEM represents poorly are
# those to which MEG is least sensitive. The magnetic field is not affected by the
# radially symmetric part of the volume currents, which is why MEG source
# estimates are largely insensitive to the skull conductivity while EEG estimates
# are not :footcite:`HuangEtAl2016`. A BEM is a reasonable model for MEG, but for
# EEG it is the weakest part of the analysis, and this is the case the FEM model
# addresses.
#
# References
# ----------
# .. footbibliography::
