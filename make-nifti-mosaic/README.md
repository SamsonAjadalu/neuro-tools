# make-nifti-mosaic

Render compatible 3D NIfTI underlay/overlay pairs as PNG mosaics.

## Installation

From the repository root, run:

```bash
bash setup.sh
```

Run the tool from this directory:

```bash
python3 make_nifti_mosaic.py --help
```

## Single-file workflow

```bash
python3 make_nifti_mosaic.py \
  --underlay anat.nii.gz \
  --overlay func.nii.gz \
  --underlay-cmap gray \
  --overlay-cmap dark_to_bright_red \
  --output qc.png
```

Required options: `--underlay`, `--overlay`, and `--output`.

## Folder workflow

```bash
python3 make_nifti_mosaic.py \
  --input /path/to/fmri_proc \
  --patterns qc_patterns.txt \
  --output /path/to/QC
```

Each section specifies its underlay, overlay, and output. Use `{subject}` when
the matching files are subject-specific:

```ini
underlay = {subject}/anat_proc/anat1_2std.nii.gz
overlay = {subject}/anat_proc/subpipe_001/anat_procss.nii.gz
output = QC/{subject}.png
```

A single matching file can be used for every subject. A pattern that matches
multiple subject files includes `{subject}` to pair them explicitly.

The default patterns example is [qc_patterns.txt](qc_patterns.txt).

## Options

```text
--mask PATH
--sagittal-mm MM [MM ...]
--coronal-mm MM [MM ...]
--axial-mm MM [MM ...]
--n-slices INT                    default: 10
--min-active-percent FLOAT        default: 1
--min-active-voxels INT           default: 10
--underlay-cmap NAME              default: gray
--overlay-cmap NAME               default: jet
--overlay-alpha FLOAT             default: 0.5
--signed-overlay
--signed-threshold FLOAT          default: 0
--signed-max FLOAT                default: automatic
--vmin FLOAT --vmax FLOAT
--title TEXT
--dpi INT                         default: 300
```

Both colormap options accept [Matplotlib colormap names](https://matplotlib.org/stable/gallery/color/colormap_reference.html)
such as `viridis` and `magma_r`. `dark_to_bright_red` maps lower values to dark
red and higher values to bright red using only shades of red.

`S`, `C`, and `A` represent sagittal/world x, coronal/world y, and axial/world
z. Manual coordinates use millimetres.
Axial and coronal panels use neurological orientation: the subject's left
appears on image left.

Automatic selection produces axial views.

Without `--mask`, the tool sums the absolute overlay values in each axial
slice. `--min-active-percent 1` keeps slices with at least 1% of the activity
of the most active slice.

With `--mask`, `--min-active-voxels` sets the minimum number of active mask
voxels required in a slice.

Binary overlays use `[0, 1]` automatically. Continuous overlays use
percentile-based display
limits when `--vmin` and `--vmax` are omitted; provide them together to set
explicit limits.

Signed overlays use one signed NIfTI map and display its positive and negative
values with red-to-yellow and blue-to-green scales. Values below the absolute
`--signed-threshold` are transparent. `--signed-max` sets the shared absolute
display limit; larger magnitudes use the endpoint color. When omitted, the
maximum visible absolute value sets the scale. Signed overlays show a separate
numeric colorbar for each sign present in the selected views. `--signed-max`
must exceed the threshold; `--vmin` and `--vmax` are reserved for normal
single-scale overlays.

The equivalent pattern settings are:

```ini
signed_overlay = true
signed_threshold = 2
signed_max = 4
```

## Patterns file

Each section defines one output configuration. Underlay, overlay, and mask
entries resolve to `.nii`
or `.nii.gz` files. The output entry resolves to a `.png` file.

```ini
[func_anat]
underlay = {subject}/anat_proc/subpipe_001/anat_warped.nii.gz
overlay = {subject}/func_proc_p1/subpipe_001/postwarp/func1_warped_tav.nii.gz
output = {subject}/func_anat_alignment.png
underlay_cmap = gray
overlay_cmap = dark_to_bright_red
overlay_alpha = 0.33
sagittal_mm = -50 -8 30
coronal_mm = -65 -20 54
axial_mm = -6 13 58
```

Supported section settings:

```text
mask
sagittal_mm
coronal_mm
axial_mm
n_slices
min_active_percent
min_active_voxels
underlay_cmap
overlay_cmap
overlay_alpha
signed_overlay
signed_threshold
signed_max
vmin
vmax
title
dpi
```

## Precedence

```text
CLI > pattern section > built-in default
```

Coordinate lists follow the same order. A higher-priority list replaces the
lower-priority list.
