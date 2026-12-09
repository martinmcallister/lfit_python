# LFIT_PYTHON
`lfit_python` fits the eclipse lightcurves of cataclysmic variable (CV) stars, using the [`lfit_rs`](https://github.com/StuartLittlefair/rust_lfit) lightcurve model and MCMC sampling. Fitting one eclipse at a time can't easily cope with lightcurves with lots of flickering, and can't share parameters (e.g. the eclipse width) between eclipses. This software uses a tree structure to group eclipses into branches that can share some parameters but not others.

## Setting up an MCMC run
The input file will define how a model is set up, and some of the details for the MCMC fit. It's almost certainly easier to understand the structure by looking at the [example](examples/mcmc_input.dat) file, and the comments in it should explain what the parameters mean. Something that may not be 100% clear, however, is how labels work - a parameter typically looks like this:
`variableName_nodeLabel`. The underscore separates the two, with the former telling the code which of the [model parameters](#model-parameters) is being set, and the latter telling it which node (i.e. band or eclipse) it belongs to. Similarly, `lfit-wdparams` needs an input configuration, and this [example](examples/wdinput.dat) is also given.


## lfit_rs: functional knowledge you're gonna need

[`lfit_rs`](https://github.com/StuartLittlefair/rust_lfit) calculates the model lightcurve of a CV. It's installed automatically as a dependency of this package (`pip install lfit-rs` if you want it on its own).

`lfit_rs` operates not in time space, but rather in phase space. This necessitates a bit of pre-processing to get a lightcurve from the raw format, into flux as a function of eclipse phase. The eclipse minimum is assumed to occur at phase 0.0, though a variable in the model is a phase offset to tweak this... as a last resort! Good ephemeral data is much better than putting a plaster on the problem.

To reiterate - `lfit_rs` will output a lightcurve in `phase`, `flux`.

The module has, essentially, one main useful object with one main function. The `lfit_rs.CV` class handles the four components that are considered (namely, the disc, donor star, white dwarf, and bright spot), and puts them all together for you. These components _can_ be called individually, but this **usually** is more useful for diagnostics than for modelling. `lfit_rs.CV` has a `calcFlux()` method, which will make up your lightcurve. After a call to `calcFlux()`, the `ywd`, `yd`, `ys` and `yrs` attributes hold the white dwarf, disc, bright spot and donor fluxes.

### Model parameters

`lfit_rs.CV` takes the CV parameters as a list, in a specific order. The last four are only supplied when using the (more computationally expensive) complex bright spot (BS) model, which is switched on with `complex = 1` in the input file. See [Savoury et al. (2011)](https://ui.adsabs.harvard.edu/abs/2011MNRAS.415.2025S/abstract) for a fuller description.

| # | Name | Description |
|---|------|-------------|
| 1 | `wdFlux` | white dwarf flux at maximum light |
| 2 | `dFlux` | disc flux at maximum light |
| 3 | `sFlux` | bright spot flux at maximum light |
| 4 | `rsFlux` | donor flux at maximum light |
| 5 | `q` | mass ratio |
| 6 | `dphi` | full width of white dwarf at mid ingress/egress |
| 7 | `rdisc` | radius of accretion disc (scaled by distance to inner lagrangian point XL1) |
| 8 | `ulimb` | linear limb darkening parameter for white dwarf |
| 9 | `rwd` | white dwarf radius (scaled to XL1) |
| 10 | `scale` | bright spot scale (scaled to XL1) |
| 11 | `az` | the azimuth of the bright spot strip, measured w.r.t. the tangent to the disc at the bright spot, so usually close to 0 (see note below) |
| 12 | `fis` | the fraction of the bright spot's flux which radiates isotropically |
| 13 | `dexp` | the exponent which governs how the brightness of the disc falls off with radius |
| 14 | `phi0` | a phase offset |
| 15 | `exp1` | [complex BS only] BS strip first exponent |
| 16 | `exp2` | [complex BS only] BS strip second exponent |
| 17 | `tilt` | [complex BS only] BS strip emission tilt, away from normal |
| 18 | `yaw` | [complex BS only] BS strip emission yaw, away from normal |

**Bright spot azimuth:** earlier versions of `lfit_rs` measured `az` from the line of centres between the stars, where typical values were around 100–150°. It is now measured from the tangent to the disc rim at the bright spot, so it should be roughly 0. The same `az` therefore gives a different bright spot orientation than before. To convert an old value, use

    az_new = az_old - (θ_bs + 90°)

where `θ_bs = atan2(y_bs, x_bs)` is the position angle of the bright spot, measured from the line of centres. `θ_bs` depends on `q` and `rdisc`, so each eclipse (and each parameter set) must be converted separately, and priors on `az` need setting afresh. For example, with `roche`:

```python
import numpy as np
import roche

r, _ = roche.bspot(q, rdisc * roche.xl1(q))
az_new = az_old - (np.degrees(np.arctan2(r.y, r.x)) + 90.0)
```

The [example input file](examples/mcmc_input.dat) uses the new convention.

```python
import lfit_rs
import numpy as np

pars = [wdFlux, dFlux, sFlux, rsFlux, q, dphi, rdisc, ulimb, rwd, scale, az, fis, dexp, phi0]

# initialise the CV
cv = lfit_rs.CV(pars)

phase = np.linspace(-0.3, 0.3, 300)
flux = cv.calcFlux(pars, phase)

# later, with new parameters
flux = cv.calcFlux(new_pars, phase)
```

Note that the CV is created once, with the initial parameters, and new parameters are then passed to `calcFlux()`. This is because tweaking the parameters a bit is much less expensive than building the model from scratch - when running an MCMC as fast as possible, this saving adds up! Each eclipse node in `lfit_python` keeps its own `CV` object for this reason.

By default, `lfit_rs` uses an analytical approximation (Kopal 1959) for the donor's ellipsoidal variation, rather than a tiled donor star. This is fine when the donor contributes little light, as is usual for these CVs, but see the `lfit_rs` documentation (the `nlat_donor` option) if you care about the donor flux itself.

### Limb Darkening

The model is usually only very dimly sensitive to the limb darkening coefficient (LDC), as this parameter only comes into play _during_ the WD ingress and egress. As such, it's recommended to first make a fit with a naiive LDC, then use the resulting WD model to calculate the value of the LDC that _should_ have been used, and conduct another fit with the new LDC.

### Quickly diagnosing a fittable eclipse

Something that is important to understand is that the location of the BS ingress and egress, in conjuntion with the width of the eclipse and the size of the disc, constrains the mass ratio, q. It is crucial to be able to resolve these BS features in order to lift degeneracy between the other three.

### Real world data considerations

One thing I'd be remiss not to mention is the bin width. When comparing models to data, we must account for the duration of a single exposure - if we don't, then periods where the flux is changing rapidly (i.e. the highly important ingresses and egresses), would be incorrect. `calcFlux()` can also take a `width` argument, which is the phase width of each data point; the model flux is then averaged over a bin of that width centred on each phase. Without it, `lfit_rs` evaluates the flux at each phase alone. `lfit_python` always passes widths, which it infers from the spacing of the data points. This will often not be an issue if your observations are successive, i.e. negligible dead time between frames, but if this is _not_ the case (as it often is), you must define the widths yourself!

These are, obviously, proxy parameters for the actual physical parameters of the system. The resulting chain from the MCMC simulation can be converted into physical parameters after the fact, using `lfit-wdparams` and `lfit-physparams`.

## Markov Chain Monte-Carlo (MCMC), emcee, and the Affine-Invariant Ensemble Sampler (AIES)

[`emcee`](https://github.com/dfm/emcee) is the workhorse of this fitting process. MCMC essentially works by taking an initial position in parameter space, tweaking it a bit, and seeing if the fit to data improves. If it does, great, move there. If it doesn't, the 'walker' still has a finite chance to move to the new position anyway. This helps (in theory) to stop the walker from getting trapped in local minima; a core property of an MCMC is that it will explore 100% of the parameter space, given an infinite amount of time. Over time, the areas(or volumes) of parameter space that have a better fit to the data will accumulate more 'footprints' from the walkers, and the sampling frequencies will eventually converge towards the posterior distribution of the model.

It's hopefully obvious that we generally have less than infinite computer time. There are various algorithms that tweak the outline above, and the one currently used is the AIES. The `emcee` [paper](https://arxiv.org/abs/1202.3665) has a better explaination than I can give, so I recommend reading that rather than this, but here's a digested version. The chain uses many walkers rather than just one. When proposing new steps, a walker takes a random peer, and leapfrogs over its position by some fraction. This gives the proposed 'stretch move' new position of the walker. This is repeated (in parallel) for each walker's position, and then proceeds as normal - if it's a better fit, accept, if it isn't, roll some dice to see if it's accepted anyway. Note that this means that the walkers are **_not_** independant of each other, so don't use Gelman-Rubin convergence testing on these chains!

## wdparams

`lfit-wdparams` is essentially a thin version of `lfit-mcmcfit`, only this time it takes the white dwarf fluxes found in a chain file as the 'observation', and fits white dwarf model atmosphere colours (the DA models found [here](http://www.astro.umontreal.ca/~bergeron/CoolingModels/)) to them. Using it is pretty much the same as using `lfit-mcmcfit`.

## The model

This package uses a tree structure to group observational data. It's easier to explain with a diagram;

```
                       Trunk
                         |
                        / \
            Branch1 ---     --- Branch2
               |                  |
              / \                / \
         leaf1   leaf2      leaf3   leaf4
```

Parameters are set from the top with an ordered list (as per `emcee` docs), and sorted down into the branches and leaves by the model structure. The eclipses are stored and modelled on the leaves, with the branches separating different observational filters and the `Trunk` storing the global parameters, `q`, `dphi`, and `rwd`. When we want to evaluate an eclipse fit, say that of `leaf1`, we call `leaf1.calcFlux`. This retrieves the parameters it inherits from its parent, `Branch1`, and grandparent, `Trunk`, passes them off to `lfit_rs.CV`, and returns the result.

The `lfit_python.likelihood` likelihood and prior functions take a parameter vector and an already constructed model. They update that model's variable parameters in place.

By segregating the eclipses like this, rather than fitting each individually, much better constraints on parameters can be achieved, even with less than stellar data. CV flickering can cause the BS ingress and egress to be ambiguous, as the amplitude of this stochastic process is often similar to the size of the BS features. It is unlikely that two eclipses will be unfortunate enough to be masked in this way _in the same place_, so by fitting them together, the MCMC should find it preferable to settle on the feature common to them both. Similarly, the white dwarf and donor fluxes (which should not change on human timescales) should be constant between eclipses - hence are shared at the branch level.

### If you want to use this

The core functionality is agnostic to the model being fitted, and sub-classed to work with `lfit_rs` & `emcee`. This means that this structure should be _relatively_ easy to apply to other models in similar use-cases. The tree is constructed of `Node`s, that can have at most one parent, and any number of children. It can also be arbitrarily deep, for example the above illustration could have two levels of branches, one separating branches, and another layer separating observations that are distant in time, for a 4-layer model.

## Fitting the Proxy Parameters

Actually using the software is fairly easy. In essence,

1. Write a configuration file defining the initial conditions, and parameters of the MCMC. The [examples](examples/) folder contains configuration files that are documented reasonably well, just change the relevant parameters.
2. Run the fit with the input file: `lfit-mcmcfit mcmc_input.dat`
3. Wait. The chain is written to `chain_prod.h5`, and a summary (figures in `Initial_figs/` and `Final_figs/`, results in `modparams.csv`) is made at the end. Re-make the summary with `lfit-summary chain_prod.h5 mcmc_input.dat`. The lightcurve figures are sized for a two-column-wide journal figure by default; pass `--figsize one-column` for a single column, or `--figsize WIDTH,HEIGHT` in inches.
4. Fit the white dwarf fluxes with its relevant input file: `lfit-wdparams wdinput.dat`
5. Use `lfit-limbdark LOGG E_LOGG TEFF E_TEFF` to calculate the limb darkening coefficient of this WD model
6. Repeat steps 1-4 with the new value of limb darkening, until the value doesn't change. `lfit-update-input mcmc_input.dat chain_prod.h5` copies the chain medians into the input file as new starting values.
7. Use `lfit-physparams chain_prod.h5 TWD E_TWD PERIOD E_PERIOD` to compute the physical system parameters, <a href="https://www.codecogs.com/eqnedit.php?latex=$q,&space;M_{wd},&space;R_{wd},&space;M_2,&space;R_2,&space;sep,&space;K_{wd},&space;K_2,&space;inclination,&space;log(g)$" target="_blank"><img src="https://latex.codecogs.com/gif.latex?$q,&space;M_{wd},&space;R_{wd},&space;M_2,&space;R_2,&space;sep,&space;K_{wd},&space;K_2,&space;inclination,&space;log(g)$" title="$q, M_{wd}, R_{wd}, M_2, R_2, sep, K_{wd}, K_2, inclination, log(g)$" /></a>
8. Analyse results!

In reality, this is often iterative, and the result of one chain leads into the start position of another, until convergence is reached. Then, the resulting converged chain is fed into `lfit-wdparams` and `lfit-physparams` for conversion into physical parameters.

### Sampling with pocoMC instead

`lfit-pocomc mcmc_input.dat` samples the posterior with [pocoMC](https://pocomc.readthedocs.io) (preconditioned Monte Carlo) instead of `emcee` (needs `pip install -e ".[pocomc]"`). It starts from the priors rather than from the starting values in the input file, and also estimates the Bayesian evidence. The posterior samples are written to `chain_pocomc.h5`, which `lfit-summary`, `lfit-update-input` and `lfit-wdparams` read like an `emcee` chain (`lfit-physparams` can't read it yet). The usual summary is made at the end, along with `Final_figs/pocomc_run.pdf`, which shows how the run progressed.

The sampler's state is saved to `pocomc_states/` every two iterations (`--save-every`). If a run is interrupted, `lfit-pocomc mcmc_input.dat --resume` continues it from the latest state; resuming a finished run with a larger `--n-total` collects more samples. `-n/--nproc` sets the number of processes (default: `nthread` from the input file); keep `--n-active` a multiple of it. See `lfit-pocomc --help` for the other sampler settings.

Other tools:

- `lfit-watch [mcmc_input.dat]` opens a bokeh app to inspect the model and adjust starting parameters (needs `pip install -e ".[watch]"`).
- `lfit-cvview [mcmc_input.dat]` opens a bokeh app showing the CV model as seen from Earth, with sliders for the model parameters and orbital phase, and the model lightcurve below it. The sliders start from the input file's values and span its priors, or start from typical values without one (needs `pip install -e ".[watch]"`).
- `lfit-reddening TARGET` looks up the Gaia parallax and E(B-V) towards a target (needs `pip install -e ".[reddening]"`).

Every command takes `--help`.

## Installation

```bash
git clone https://github.com/StuartLittlefair/lfit_python.git
cd lfit_python
pip install -e .            # or: pip install -e ".[watch,reddening,dev]"
```

This installs the `lfit-*` commands and the `lfit_python` package, along with its dependencies, including [`lfit_rs`](https://pypi.org/project/lfit_rs/) and [`roche`](https://pypi.org/project/roche/). The white dwarf model tables (Bergeron, Wood, Panei, Hamada, Gianninas) are included in the package.

Run the tests with `pytest`.

### Package layout

```
src/lfit_python/
  model.py            generic Node/Param tree
  cv_model.py         CV eclipse nodes, Lightcurve, construct_model
  likelihood.py       ln_prior, ln_like, ln_prob for samplers
  priors.py           joint prior for pocoMC (used by lfit-pocomc)
  sampling.py         walker initialisation, run_emcee
  chains.py           reading/writing emcee, pocoMC and text chains
  plotting.py         lightcurve, model tree and corner plots
  summary.py          fit_summary
  wdparams.py         WD model atmosphere fit
  physical_params.py  WD mass-radius relations, system parameters
  limbdark.py         limb darkening coefficients
  watch_app.py        bokeh app behind lfit-watch
  cv_scene.py         CV model geometry projected onto the sky
  cvview_app.py       bokeh app behind lfit-cvview
  cli/                the lfit-* commands
  data/               packaged model tables
examples/             example input files and lightcurves
tests/
```

## TODO 
- AIES samplers are [likely not suitable for parameter spaces with N > ~5](https://statmodeling.stat.columbia.edu/2017/03/15/ensemble-methods-doomed-fail-high-dimensions/). Should we move to a different algorithm?
  - Lipschitz optimisation may work well for this case (it is highly likely to find the global minimum, unless the likelihood is extremely concentrated) - though there are two problems. High dimensionality means many samples are necessary to characterise the gradient, and if the likelihood is very sharply peaked and otherwise smooth the global maximum can be easily missed. 
    - What about a burn-in with the MCMC, followed by optimisation by Lipschitz? This would localise it on the sharp peak and avoid that issue, potentially. Then, with a decent estimate of maximum gradient to work with, we can be confident that it will find the global maximum (or minimum, whatever.)


[![Codacy Badge](https://api.codacy.com/project/badge/Grade/e32287a32e864c278f1a06beeeb8e7fb)](https://www.codacy.com/manual/wildjames/lfit_python?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=wildjames/lfit_python&amp;utm_campaign=Badge_Grade)
