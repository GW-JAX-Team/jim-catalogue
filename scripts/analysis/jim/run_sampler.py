#!/usr/bin/env python3
"""
Single event sampler runner for jim-catalogue.

Runs samplers on individual events. For batch processing of multiple events, use submit.sh.
"""
import argparse
import sys
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


# Map sampler names to their descriptions
SAMPLERS = {
    'blackjax-ns-aw': 'Nested sampling with acceptance walk',
    'blackjax-nss': 'Nested slice sampling',
    'flowmc': 'flowMC with normalizing flows',
    'blackjax-smc': 'Sequential Monte Carlo with adaptive tempering',
    'sharpy': 'Sequential Monte Carlo with NUTS kernel',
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
  blackjax-smc    - BlackJAX Sequential Monte Carlo with adaptive tempering
  sharpy          - Sharpy Sequential Monte Carlo with NUTS kernel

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
        default='IMRPhenomXPHM',
        help='Waveform model name (default: IMRPhenomXPHM)'
    )
    
    # flowMC and BlackJAX SMC options
    parser.add_argument(
        '--transform-mode',
        type=int,
        default=0,
        help='flowMC/BlackJAX SMC: transform mode (default: 0)'
    )
    
    parser.add_argument(
        '--likelihood-type',
        type=int,
        default=0,
        choices=[0, 1],
        help='Likelihood type: 0=base, 1=phase marginalized (default: 0)'
    )
    
    return parser


def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()
    
    description = SAMPLERS[args.sampler]

    logger.info("=" * 70)
    logger.info("Jim Catalogue Runs")
    logger.info("=" * 70)
    logger.info(f"Sampler: {args.sampler} - {description}")
    logger.info(f"Event: {args.event}")
    logger.info(f"Waveform: {args.waveform}")
    logger.info(f"Random seed: {args.seed}")
    logger.info(f"Run ID: {args.run_id if args.run_id else 'auto-generated'}")
    logger.info("=" * 70)
    logger.info("")
    
    # Import common_config here to avoid early import
    from common_config import setup_complete_configuration
    import os
    from datetime import datetime
    
    try:
        # Setup configuration
        logger.info("Setting up configuration...")
        config = setup_complete_configuration(
            event_name=args.event,
            sampler_type=args.sampler,
            waveform=args.waveform,
            transform_mode=args.transform_mode,
            likelihood_type=args.likelihood_type,
        )
        logger.info("Configuration complete!")
        logger.info("")
        
        # Create output directory
        # Use repo root outdir (go up from scripts/analysis/jim to repo root)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        base_dir = os.path.join(repo_root, "outdir")
        
        run_id = args.run_id if args.run_id else datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Adjust waveform directory name for phase marginalization
        waveform_dir = args.waveform
        if args.likelihood_type == 1:
            waveform_dir = f"{args.waveform}_PM"

        output_dir = os.path.join(base_dir, waveform_dir, args.sampler, run_id, args.event)
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Output directory: {output_dir}")
        logger.info("")
        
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
            )
        elif args.sampler == 'blackjax-smc':
            from samplers.blackjax_smc import run_blackjax_smc
            run_blackjax_smc(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed
            )
        elif args.sampler == 'blackjax-nss':
            from samplers.blackjax_nss import run_blackjax_nss
            run_blackjax_nss(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed
            )
        elif args.sampler == 'sharpy':
            from samplers.sharpy import run_sharpy
            run_sharpy(
                event_name=args.event,
                config=config,
                output_dir=output_dir,
                seed=args.seed
            )
        else:
            raise ValueError(f"Unknown sampler: {args.sampler}")

        logger.info("")
        logger.info("=" * 70)
        logger.info(f"SAMPLING COMPLETED SUCCESSFULLY!")
        logger.info(f"Results saved to: {output_dir}")
        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"\nError during sampling: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
