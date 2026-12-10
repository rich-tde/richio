# Installation

RICHIO needs Python 3.10 or newer.

## The basic install

There is no PyPI release yet, so install from the source. Clone the repository
and install it in editable mode (the `-e` flag lets you pull updates with
`git pull` without reinstalling):

```bash
git clone https://github.com/YujieH3/richio.git
cd richio
pip install -e .
```

This pulls in everything the core library needs, including SciPy for threaded
slice and projection gridding. Once it finishes, import the package:

```python
import richio as rio
```

The documentation shortens `richio` to `rio` everywhere. You don't have to;
`import richio` works just as well, but the examples all use `rio`.

## Optional extras

One feature relies on a larger third-party library. It is kept separate so a
plain install stays small and quick to import, so add it only if you need it.

Shock finding ([`richio.shockfinder`](../guide/shock-finding.md)) locates shock
fronts. It also needs `numba`, which a plain install leaves out. Install richio
with the `shockfinder` extra to get it:

```bash
pip install "richio[shockfinder]"
```

## Checking it worked

The quickest test that doesn't need any data:

```python
>>> import richio as rio
>>> rio.__name__
'richio'
```

If you have a RICH snapshot on hand, open it and print a summary. This exercises
the whole reading path:

```python
snap = rio.load("snap_0042.h5")
snap.info()
```

Next: the [Quickstart](quickstart.md).
