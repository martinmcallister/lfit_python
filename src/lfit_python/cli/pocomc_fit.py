"""
Sample the posterior of an lfit model with pocoMC (preconditioned Monte Carlo).

Needs the optional extras: pip install "lfit_python[pocomc]"

    lfit-pocomc mcmc_input.dat

The sampler's state is saved every few iterations, so an interrupted run can be
continued with --resume (which can also continue a finished run with a larger
--n-total). At the end the posterior samples are written to the chain file, and
the usual summary is made from it: Initial_figs/, Final_figs/ and modparams.csv,
plus Final_figs/pocomc_run.pdf showing how the run progressed.
"""

import argparse
import re
import sys
from importlib.util import find_spec
from pathlib import Path

import configobj

CHAIN_FNAME = "chain_pocomc.h5"
STATES_DIR = "pocomc_states"
STATE_LABEL = "pmc"
FLOWS = ["nsf3", "nsf6", "nsf12", "maf3", "maf6", "maf12"]


def latest_state(states_dir, label=STATE_LABEL):
    """The state file to resume from: the final state of a finished run,
    otherwise the one from the latest iteration. None if there are none."""
    states = Path(states_dir)
    final = states / "{}_final.state".format(label)
    if final.is_file():
        return final
    pattern = re.compile(r"{}_(\d+)\.state".format(re.escape(label)))
    numbered = []
    for path in states.glob("{}_*.state".format(label)):
        match = pattern.fullmatch(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    return max(numbered)[1] if numbered else None


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        epilog="Settings not given here are pocoMC's defaults; see its documentation.",
    )
    parser.add_argument("input", help="the mcmcfit input file")

    run = parser.add_argument_group("sampling")
    run.add_argument(
        "--n-effective",
        type=int,
        default=512,
        help="effective sample size kept at each temperature (default: 512)",
    )
    run.add_argument(
        "--n-active",
        type=int,
        default=256,
        help="particles moved at each iteration; make it a multiple of --nproc "
        "(default: 256)",
    )
    run.add_argument(
        "--n-total",
        type=int,
        default=4096,
        help="effectively independent posterior samples to collect (default: 4096)",
    )
    run.add_argument(
        "--n-evidence",
        type=int,
        default=4096,
        help="importance samples for the evidence estimate; 0 uses the SMC "
        "estimate instead (default: 4096)",
    )
    run.add_argument(
        "--flow",
        choices=FLOWS,
        default="nsf6",
        help="normalizing flow used to precondition the MCMC (default: nsf6)",
    )
    run.add_argument(
        "--precondition",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="precondition the MCMC with the normalizing flow (default: on)",
    )
    run.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="adapt the effective sample size to the number of unique "
        "particles (default: on)",
    )
    run.add_argument(
        "--metric",
        choices=["ess", "uss"],
        default="ess",
        help="effective or unique sample size, used to pick the next "
        "temperature (default: ess)",
    )
    run.add_argument(
        "--sample",
        choices=["tpcn", "rwm"],
        default="tpcn",
        help="MCMC kernel: t-preconditioned Crank-Nicolson or random-walk "
        "Metropolis (default: tpcn)",
    )
    run.add_argument(
        "--n-steps",
        type=int,
        help="MCMC steps per iteration once logP stops improving "
        "(default: half the number of parameters)",
    )
    run.add_argument(
        "--n-max-steps",
        type=int,
        help="maximum MCMC steps per iteration (default: 10 x --n-steps)",
    )
    run.add_argument(
        "--train-frequency",
        type=int,
        help="train the flow every this many iterations "
        "(default: n_effective // n_active)",
    )
    run.add_argument("--seed", type=int, help="random seed")

    par = parser.add_argument_group("parallelism")
    par.add_argument(
        "-n",
        "--nproc",
        type=int,
        help="likelihood processes (default: nthread from the input file, or 1)",
    )
    par.add_argument(
        "--pytorch-threads",
        type=int,
        default=1,
        help="threads for training the flow (default: 1)",
    )

    out = parser.add_argument_group("output")
    out.add_argument(
        "--chain",
        default=CHAIN_FNAME,
        help="chain file to write (default: {})".format(CHAIN_FNAME),
    )
    out.add_argument(
        "--states-dir",
        default=STATES_DIR,
        help="where to save the sampler state (default: {})".format(STATES_DIR),
    )
    out.add_argument(
        "--save-every",
        type=int,
        default=2,
        help="save the sampler state every this many iterations; 0 to never "
        "save (default: 2)",
    )
    out.add_argument(
        "-r",
        "--resume",
        nargs="?",
        const="latest",
        metavar="STATE",
        help="continue from a saved state file (default: the latest in "
        "--states-dir). The sampling settings saved with it are used, apart "
        "from --n-total and --n-evidence",
    )
    out.add_argument(
        "--no-corners",
        dest="corners",
        action="store_false",
        help="do not make the corner plots",
    )
    return parser.parse_args(argv)


def resume_path(args):
    """The state file to resume from, or None for a new run. Exits if a new
    run would mix its states with those of an earlier run."""
    if args.resume is None:
        if latest_state(args.states_dir) is not None:
            sys.exit(
                "{} holds the saved state of an earlier run: continue it with "
                "--resume, or delete it to start again.".format(args.states_dir)
            )
        return None
    path = latest_state(args.states_dir) if args.resume == "latest" else args.resume
    if path is None or not Path(path).is_file():
        sys.exit("No saved state to resume from in {}".format(args.states_dir))
    return Path(path)


def main(argv=None):
    args = parse_args(argv)

    if find_spec("pocomc") is None:
        sys.exit('lfit-pocomc needs pocoMC: pip install "lfit_python[pocomc]"')

    import pocomc as pc

    from ..chains import write_pocoMC_chain
    from ..cv_model import construct_model
    from ..likelihood import init_worker, model_pool, worker_ln_like
    from ..plotting import plot_pocomc_run
    from ..priors import CustomPrior
    from ..summary import fit_summary

    resume = resume_path(args)
    nproc = args.nproc
    if nproc is None:
        nproc = int(configobj.ConfigObj(args.input).get("nthread", 1))

    model = construct_model(args.input)
    prior = CustomPrior(model)

    print(
        "pocoMC: {} parameters, {} active particles, {} effective, "
        "{} posterior samples wanted, {} process(es)".format(
            prior.dim, args.n_active, args.n_effective, args.n_total, nproc
        )
    )
    if resume is not None:
        print("Resuming from {}".format(resume))
    if nproc > 1 and args.n_active % nproc:
        print(
            "Warning: --n-active ({}) is not a multiple of --nproc ({}), so "
            "some processes will sit idle.".format(args.n_active, nproc)
        )

    # Each process keeps its own copy of the model, so only parameter vectors
    # are sent to the workers: see the notes in likelihood.py
    init_worker(model)
    pool = model_pool(nproc, model) if nproc > 1 else None
    try:
        sampler = pc.Sampler(
            prior=prior,
            likelihood=worker_ln_like,
            n_dim=prior.dim,
            n_effective=args.n_effective,
            n_active=args.n_active,
            flow=args.flow,
            precondition=args.precondition,
            dynamic=args.dynamic,
            metric=args.metric,
            sample=args.sample,
            n_steps=args.n_steps,
            n_max_steps=args.n_max_steps,
            train_frequency=args.train_frequency,
            pytorch_threads=args.pytorch_threads,
            pool=pool,
            output_dir=args.states_dir,
            output_label=STATE_LABEL,
            random_state=args.seed,
        )
        sampler.run(
            n_total=args.n_total,
            n_evidence=args.n_evidence,
            resume_state_path=resume,
            save_every=args.save_every or None,
        )
    finally:
        # also stops the workers straight away if the run is interrupted
        if pool is not None:
            pool.terminate()

    write_pocoMC_chain(args.chain, model, sampler)
    logz, logz_err = sampler.evidence()
    if logz_err is None:
        print("\nlog evidence: {:.3f}".format(logz))
    else:
        print("\nlog evidence: {:.3f} +/- {:.3f}".format(logz, logz_err))
    print("Wrote the posterior samples to {}\n".format(args.chain))

    Path("Final_figs").mkdir(exist_ok=True)
    plot_pocomc_run(sampler.results, "Final_figs/pocomc_run.pdf")
    fit_summary(args.chain, args.input, automated=True, corners=args.corners)


if __name__ == "__main__":
    main()
