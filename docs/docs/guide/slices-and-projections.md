# Slices and projections

RICH does not lay the gas out on a neat grid. Instead it tracks a cloud of
irregular cells (a Voronoi mesh) that move with the flow, packed closely where
the gas is interesting and sparse where it is not. That is good for the
simulation, but most analysis and almost every plot wants the data on a plain
rectangular grid. This page is about getting there: taking a flat 2-D **slice**
through the volume, or a **projection** that adds the gas up along a line of
sight.

To turn an irregular cloud into a grid, RICHIO lays down the grid points and, for
each one, finds the nearest cell and copies its value. The "find the nearest
cell" step uses a k-d tree, a structure built for that kind of nearest-neighbour
search.

The methods here return the data. If you would rather get a finished figure in
one call, see [Plotting](plotting.md); those methods wrap these and add the
drawing.

## Slice: a plane through the volume

[`snap.slice`](../api/data.md) samples a field on a flat plane:

```python
sliced, xspace, yspace = snap.slice("density", res=512)
```

You get back three things: the 2-D array of values, and the x and y coordinates
of its columns and rows. That is the shape `pcolormesh` (or
[`scalar_map`](plotting.md)) wants.

The arguments you will reach for most:

- `data`: the field name (or a raw array, if you have computed something
  yourself).
- `res`: the grid resolution. A single number gives a square grid; a pair
  `(nx, ny)` gives a rectangle.
- `plane`: which plane to cut, `"xy"` (the default), `"yz"`, or `"zx"`.
- `slice_coord`: where along the perpendicular axis to take the cut (default `0`,
  the middle).
- `box_size`: the region to cover (see below); taken from the snapshot if you
  leave it out.
- `unit_system`: the units of the returned values (default `"cgs"`).

## Project: add up along a line of sight

[`snap.project`](../api/data.md) integrates a field through the volume,
collapsing one axis to produce a column map, column density for instance:

```python
column, xspace, yspace = snap.project("density", res=256, plane="xy")
```

It traces one ray per pixel through the Voronoi cells with
[vortrace](https://github.com/gusbeane/vortrace) and sums the field times the
path length in each cell. With `plane="xy"` (the default) it adds up along z.

[`snap.project_grid`](../api/data.md) computes the same column on a resampled
3-D grid instead, summing the field times the cell depth along the viewing axis.
It queries and integrates bounded slabs one at a time, so it does not keep a
full 3-D index cube and a full 3-D field cube in memory.

## Photospheres along adaptive rays

[`richio.analysis.find_photosphere`](../api/analysis.md) locates the first
optical-depth crossing along a straight ray. It uses the full simulation box
and native nearest-cell values, independently of any plotting or projection grid:

```python
import numpy as np
import unyt as u
import richio

snap = richio.load("snap_0042.h5")
coordinates = u.unyt_array([snap.X, snap.Y, snap.Z]).T
alpha = richio.opacity.rosseland_alpha(snap.T, snap.rho)
points = u.unyt_array([[20, 0, 0], [30, 0, 0]], "Rsun")
result = richio.analysis.find_photosphere(
    coordinates, alpha, snap.volume, snap.box, points,
    direction=[1, 0, -1],
)
print(result["position"][result["found"]])
```

Each point defines a line through the box. `direction` is the **inward travel
direction**, normalized internally; it can be any nonzero 3-D vector, or one
vector per point. For an observer above the box, use `[0, 0, -1]`. The ray
starts at its box-entry point and stops at the first accumulated `target_tau`
(default `2/3`), or at the opposite box boundary. A ray with no crossing has
`found=False` and a NaN photosphere position. Use the original snapshot's box
and cells for the full domain; a clipped snapshot defines a smaller domain.

The trial step is the smaller of `cell_fraction * volume**(1/3)` and
`max_delta_tau / alpha`, with defaults `0.25` and `0.1`. It is also clipped to
the ray endpoint. A smaller or more opaque cell at the trial endpoint triggers
step reduction. Optical depth accumulates by endpoint trapezoids; the final
crossing solves the integral of linear opacity inside that interval. This is
adaptive sampling, not an exact traversal of native cell faces. `alpha` must
have inverse-length units: the opacity helpers' `*_alpha` functions already
include density. Material outside the simulation box is not included.

For a complete integral between two specified points, use
`richio.analysis.integrate_optical_depth`. Its default `max_delta_tau=None`
retains cell-size-controlled sampling without taking a step for every 0.1 of
optical depth in a very thick interior. Both functions accept a reusable
SciPy KD tree; its numeric coordinates must use exactly the units and cell
ordering of `coordinates`. Neither function creates a 3-D grid or writes files.

## Using CPU cores

Slices and grid projections use eight threads for the nearest-neighbour query
by default. You can choose the thread count on both the data and plotting APIs:

```python
sliced, x, y = snap.slice("density", res=512, workers=4)
column, x, y = snap.project_grid("density", res=512, workers=8)
snap.plots.projection("density", res=512, method="grid", workers=8)
```

Use `workers=1` for serial execution and `workers=-1` to ask SciPy to use every
available core. Eight is a safer default on shared compute nodes: using every
visible core can oversubscribe a job allocation and may be slower once the query
has saturated. Only the k-d tree query is threaded; snapshot I/O and tree
construction remain serial. `project` uses vortrace's OpenMP threads instead,
set with the `OMP_NUM_THREADS` environment variable.

## Concentrating projection samples near a physical axis

Three-dimensional grids are linear by default. For domains that span both
negative and positive coordinates, such as a thin TDE stream around `z=0`, a
plain logarithmic axis is not defined. RICHIO therefore offers an opt-in
**sinh** axis:

```python
column, x, y = snap.project_grid(
    "density",
    res=(256, 256, 512),
    plane="xy",
    spacing=("linear", "linear", "sinh"),
    sinh_scale=2 * rstar,
)
```

The physical Z coordinates are generated from uniformly spaced transformed
coordinates `s` using `z = sinh_scale * sinh(s)`. Spacing is nearly linear near
zero and grows smoothly toward both ends of the box. `sinh_scale` controls the
central region: a larger value approaches a linear grid, while a smaller value
puts more samples near zero and makes the outer cells wider.

The three `spacing` entries always refer to physical X, Y, and Z—even when
`plane` permutes the returned axes. A scalar `sinh_scale` applies to every sinh
axis; use a three-element sequence to set them separately:

```python
indices, x, y, z = snap.to_3dgrid(
    res=(256, 256, 512),
    spacing=("linear", "linear", "sinh"),
    sinh_scale=(None, None, 2 * rstar),
)
```

Bare scales use RICH code-length units. Linear spacing remains the default
because the best sinh scale depends on the structure and quantity being
integrated. Check convergence before using it for scientific measurements.

## Choosing the region with `box_size`

Both methods accept a `box_size` that picks out the rectangle (or box) to sample,
in RICH length units unless you pass `unyt` quantities. For a slice, you can give
it two ways:

```python
snap.slice("density", res=512, box_size=[-20, -10, 20, 10])           # 4 numbers: x0, y0, x1, y1
snap.slice("density", res=512, box_size=[-20, -10, -5, 20, 10, 5])    # 6 numbers: full box
```

The four-number form is the convenient one for a slice: it is the in-plane
rectangle. The six-number form gives the full box bounds, the same layout as
`snap.box`. Projections, which work in 3-D, use the six-number form.

## Sampling several fields on the same grid

Building the k-d tree is the slow part. If you want several fields on the *same*
grid, say density, temperature, and pressure for one slice, rebuilding that grid
three times is wasteful. So RICHIO lets you build it once.

`to_3dgrid` (and its 2-D companion `to_2dgrid`) do the geometry and the
nearest-cell search, then hand back an array of indices: for each grid point, the
position of the cell that landed there in the original data. Index any field with
that array and you get the field on the grid, with no extra work:

```python
# 3-D grid: i has shape (nx, ny, nz)
i, x, y, z = snap.to_3dgrid(res=128)

rho = snap.density[i]        # all three are on the identical grid,
T   = snap.temperature[i]    # and the tree was only built once
P   = snap.pressure[i]
```

The same idea in 2-D:

```python
i, x, y = snap.to_2dgrid(res=512, plane="xy", slice_coord=0)
rho = snap.density[i]
T   = snap.temperature[i]
```

`slice` is a thin wrapper over `to_2dgrid`: it calls it to get `i`, then looks
up the field for you.

## A few more options

Beyond `res`, `plane`, `slice_coord`, and `box_size`, these methods take:

- `selection`: a boolean mask that restricts which cells are considered before
  sampling. See the warning below before using it for a picture.
- `X`, `Y`, `Z`: which fields to use as coordinates. They default to the
  `X`/`Y`/`Z` position fields, but you can point them at others, for example
  `X="CMx", Y="CMy", Z="CMz"` to grid on centre-of-mass positions, or pass your
  own arrays.
- `volume_selection` (slices only, on by default): first drop cells far from the
  slice plane, so the k-d tree has fewer points to search. It speeds the slice up
  without changing the result.
- `workers`: how many threads to use for the nearest-neighbour search (default
  `8`); `1` is serial and `-1` uses every available core. It is accepted by
  `slice`, `project_grid`, `to_2dgrid`, `to_3dgrid`, and their plotting wrappers.
- `spacing` / `sinh_scale` (3-D grids and `project_grid`): opt into per-physical-axis
  sinh spacing while keeping linear spacing elsewhere.

!!! warning "Don't restrict a slice or projection with a value-based mask"
    The nearest-cell fill assumes the cells cover the volume. If you pass a
    `selection` (or slice a mask-based clip) that removes cells from the interior
    of the gas, the grid points over those holes get filled by the nearest
    surviving cell, which can be far away, and the picture stops meaning what it
    looks like. To restrict a picture to a region, clip by `box` instead, which
    keeps a connected chunk. Value-based masks (density, star, and the like)
    belong in analysis and statistics rather than in slices and projections. See
    [Selecting regions](selecting-regions.md).

## Next

- [Plotting](plotting.md): the one-call versions that draw the figure for you
