"""Run one Jim sampler on one catalogue event."""

import argparse
import sys

from scripts.shared.settings import BILBY_TIMING_RUN

# Map sampler names to their descriptions
SAMPLERS = {
    "blackjax-ns-aw": "Nested sampling with acceptance walk",
    "blackjax-nss": "Nested slice sampling",
    "flowmc": "flowMC with normalising flows",
    "blackjax-smc": "Sequential Monte Carlo with t-pCN and normalising-flow coordinates",
}


def create_parser():
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Jim Catalogue Runs - Single Event Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available samplers:
  blackjax-ns-aw  - BlackJAX Nested sampling with acceptance walk
  blackjax-nss    - BlackJAX Nested slice sampling
  flowmc          - flowMC
  blackjax-smc    - BlackJAX Sequential Monte Carlo with t-pCN and normalising-flow coordinates

Example:
  python -m scripts.analysis.jim.run_event blackjax-ns-aw --event GW150914_095045

For batch processing, see python -m scripts.analysis.jim.prepare_jobs --help.
""",
    )

    parser.add_argument("sampler", type=str, choices=list(SAMPLERS.keys()), help="Sampler to run")

    parser.add_argument(
        "--event", type=str, required=True, help="Event name (e.g. GW150914_095045)"
    )

    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier for output directory (default: timestamp)",
    )

    parser.add_argument(
        "--waveform",
        type=str,
        default="IMRPhenomXPHM",
        help="Waveform model name (default: IMRPhenomXPHM)",
    )

    # flowMC and BlackJAX NSS options
    parser.add_argument(
        "--transform-mode",
        type=int,
        default=0,
        help="flowMC/BlackJAX NSS: transform mode (default: 0; BlackJAX SMC ignores it)",
    )

    parser.add_argument(
        "--n-live",
        type=int,
        default=1000,
        help="BlackJAX NS AW: number of live points (default: 1000)",
    )

    parser.add_argument(
        "--likelihood-type",
        type=int,
        default=0,
        choices=[0, 1],
        help="Likelihood type: 0=base, 1=phase marginalised (default: 0)",
    )

    parser.add_argument(
        "--bilby-run-id", default=BILBY_TIMING_RUN, help="Run providing the data dump"
    )
    return parser


def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()

    description = SAMPLERS[args.sampler]

    print("Jim Catalogue Runs")
    print(f"Sampler: {args.sampler} - {description}")
    print(f"Event: {args.event}")
    print(f"Waveform: {args.waveform}")
    print(f"Random seed: {args.seed}")
    print(f"Run ID: {args.run_id if args.run_id else 'auto-generated'}")
    print()

    # Load the analysis dependencies after parsing CLI arguments
    import os
    from datetime import datetime

    from scripts.analysis.jim.event_config import setup_complete_configuration

    try:
        # Set up the configuration
        print("Setting up configuration...")
        config = setup_complete_configuration(
            event_name=args.event,
            sampler_type=args.sampler,
            waveform=args.waveform,
            transform_mode=args.transform_mode,
            likelihood_type=args.likelihood_type,
            bilby_run_id=args.bilby_run_id,
        )
        print("Configuration complete!")
        print()

        # Outputs go under the repository's outdir/
        from scripts.shared.paths import BASE_DIR

        base_dir = str(BASE_DIR / "outdir")

        run_id = args.run_id if args.run_id else datetime.now().strftime("%Y%m%d_%H%M%S")

        # Adjust the waveform directory name for phase marginalisation
        waveform_dir = args.waveform
        if args.likelihood_type == 1:
            waveform_dir = f"{args.waveform}_PM"

        output_dir = os.path.join(base_dir, waveform_dir, args.sampler, run_id, args.event)
        os.makedirs(output_dir, exist_ok=True)

        print(f"Output directory: {output_dir}")
        print()

        # Run the sampler
        if args.sampler == "blackjax-ns-aw":
            from scripts.analysis.jim.samplers.blackjax_ns_aw import run_blackjax_ns_aw

            run_blackjax_ns_aw(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed,
                n_live=args.n_live,
            )
        elif args.sampler == "flowmc":
            from scripts.analysis.jim.samplers.flowmc import run_flowmc

            run_flowmc(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed,
            )
        elif args.sampler == "blackjax-smc":
            from scripts.analysis.jim.samplers.blackjax_smc import run_blackjax_smc

            run_blackjax_smc(
                event_name=args.event, config=config, output_dir=output_dir, seed=args.seed
            )
        elif args.sampler == "blackjax-nss":
            from scripts.analysis.jim.samplers.blackjax_nss import run_blackjax_nss

            run_blackjax_nss(
                event_name=args.event, config=config, output_dir=output_dir, seed=args.seed
            )
        else:
            raise ValueError(f"Unknown sampler: {args.sampler}")

        print()
        print("SAMPLING COMPLETED SUCCESSFULLY!")
        print(f"Results saved to: {output_dir}")

    except Exception as e:
        print(f"\nError during sampling: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
