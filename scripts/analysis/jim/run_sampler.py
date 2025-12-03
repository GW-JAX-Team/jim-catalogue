#!/usr/bin/env python3
"""
Single event sampler runner for jim-catalogue.

Runs samplers on individual events. For batch processing of multiple events, use submit.sh.
"""
import argparse
import sys


# Map sampler names to their descriptions
SAMPLERS = {
    'blackjax-ns-aw': 'Nested sampling with acceptance walk',
    'flowmc': 'FlowMC with normalizing flows',
    'blackjax-smc': 'Sequential Monte Carlo with adaptive tempering',
}


def create_parser():
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Jim Catalogue Runs - Single Event Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available samplers:
  blackjax-ns-aw  - BlackJAX Nested sampling with acceptance walk
  flowmc          - FlowMC
  blackjax-smc    - BlackJAX Sequential Monte Carlo with adaptive tempering

Example:
  python run_sampler.py blackjax-ns-aw --event GW150914_095045 --run-id test_run_1
  
For batch processing, use submit.sh instead.
"""
    )
    
    parser.add_argument(
        'sampler',
        type=str,
        choices=list(SAMPLERS.keys()),
        help='Sampler to run'
    )
    
    parser.add_argument(
        '--event',
        type=str,
        required=True,
        help='Event name (e.g., GW150914_095045)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    
    parser.add_argument(
        '--run-id',
        type=str,
        default=None,
        help='Run identifier for output directory (default: timestamp)'
    )
    
    parser.add_argument(
        '--waveform',
        type=str,
        default='IMRPhenomPv2',
        help='Waveform model name (default: IMRPhenomPv2)'
    )
    
    # FlowMC-specific options
    parser.add_argument(
        '--periodic',
        action='store_true',
        default=False,
        help='FlowMC only: enable periodic boundary conditions (default: off)'
    )
    
    parser.add_argument(
        '--local-sampler',
        type=str,
        default='MALA',
        choices=['MALA', 'HMC', 'GRW'],
        help='FlowMC only: local MCMC kernel (default: MALA)'
    )
    
    return parser


def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()
    
    description = SAMPLERS[args.sampler]
    
    print("=" * 70)
    print("Jim Catalogue Runs")
    print("=" * 70)
    print(f"Sampler: {args.sampler} - {description}")
    print(f"Event: {args.event}")
    print(f"Waveform: {args.waveform}")
    print(f"Random seed: {args.seed}")
    print(f"Run ID: {args.run_id if args.run_id else 'auto-generated'}")
    print("=" * 70)
    print()
    
    # Import common_config here to avoid early import
    from common_config import setup_complete_configuration
    import os
    from datetime import datetime
    
    try:
        # Setup configuration
        print("Setting up configuration...")
        config = setup_complete_configuration(
            event_name=args.event,
            sampler_type=args.sampler,
            waveform=args.waveform,
            use_periodic=args.periodic,
            local_sampler_type=args.local_sampler,
        )
        print("Configuration complete!")
        print()
        
        # Create output directory
        # Use repo root outdir (go up from scripts/analysis/jim to repo root)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        base_dir = os.path.join(repo_root, "outdir")
        
        run_id = args.run_id if args.run_id else datetime.now().strftime("%Y%m%d_%H%M%S")
        
        output_dir = os.path.join(base_dir, args.waveform, args.sampler, run_id, args.event)
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Output directory: {output_dir}")
        print()
        
        # Run the sampler
        if args.sampler == 'blackjax-ns-aw':
            from samplers.blackjax_ns_aw import run_blackjax_ns_aw
            run_blackjax_ns_aw(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed
            )
        elif args.sampler == 'flowmc':
            from samplers.flowmc import run_flowmc
            run_flowmc(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed,
                local_sampler_type=args.local_sampler,
            )
        elif args.sampler == 'blackjax-smc':
            from samplers.blackjax_smc import run_blackjax_smc
            run_blackjax_smc(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed
            )
        else:
            raise ValueError(f"Unknown sampler: {args.sampler}")

        print()
        print("=" * 70)
        print(f"SAMPLING COMPLETED SUCCESSFULLY!")
        print(f"Results saved to: {output_dir}")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError during sampling: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
