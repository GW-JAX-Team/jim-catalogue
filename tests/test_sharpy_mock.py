#!/usr/bin/env python3
"""
Unit test for sharpy integration with simple Gaussian likelihood.
This test does not require GW data and verifies basic sharpy functionality.
"""
import jax
import jax.numpy as jnp
import numpy as np
import tempfile
import os
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

jax.config.update("jax_enable_x64", True)


def test_sharpy_mock_likelihood():
    """Test sharpy integration with simple Gaussian likelihood."""
    logger.info("=" * 70)
    logger.info("Testing Sharpy Integration with 5D Gaussian Likelihood")
    logger.info("=" * 70)

    from sharpy.smc_functions import run_sharpy

    # 5D Gaussian target (independent standard normals)
    def log_likelihood(params):
        """Simple Gaussian log-likelihood."""
        return -0.5 * jnp.sum(params**2)

    def prior(params):
        """Uniform prior (log-prob = 0 within bounds)."""
        return 0.0

    # Prior bounds: [-3, 3] for each dimension
    prior_bounds = np.array([[-3.0, 3.0]] * 5)
    boundary_conditions = np.zeros(5, dtype=int)  # All reflective

    logger.info("\nConfiguration:")
    logger.info(f"  Dimensions: {len(prior_bounds)}")
    logger.info(f"  Prior bounds: {prior_bounds[0]}")
    logger.info(f"  Particles: 500")
    logger.info(f"  Alpha (ESS threshold): 0.9")
    logger.info(f"  Step size: 0.3")

    # Create temporary output directory
    with tempfile.TemporaryDirectory() as tmpdir:
        logger.info(f"\nTemporary output directory: {tmpdir}")

        # Run sharpy
        logger.info("\nRunning sharpy SMC sampler...")
        result = run_sharpy(
            log_likelihood=log_likelihood,
            prior=prior,
            prior_bounds=prior_bounds,
            boundary_conditions=boundary_conditions,
            alpha=0.9,
            number_of_particles=500,
            step_size=0.3,
            master_key=jax.random.PRNGKey(42),
            folder=tmpdir,
            label="mock_test"
        )

        # Verify output structure
        logger.info("\nVerifying output structure...")
        assert 'posterior_samples' in result, "Missing 'posterior_samples' in result"
        assert 'logZ' in result, "Missing 'logZ' in result"
        assert 'dlogZ' in result, "Missing 'dlogZ' in result"
        assert 'SMC' in result, "Missing 'SMC' in result"

        posterior_samples = np.array(result['posterior_samples'])
        assert len(posterior_samples) > 0, "No posterior samples generated"
        assert posterior_samples.shape[1] == 5, f"Expected 5 dimensions, got {posterior_samples.shape[1]}"

        logger.info(f"  ✓ Posterior samples shape: {posterior_samples.shape}")
        logger.info(f"  ✓ Log evidence: {result['logZ']:.2f} ± {result['dlogZ']:.2f}")
        logger.info(f"  ✓ Number of SMC steps: {len(result['SMC'])}")

        # Check that result file was created
        result_file = os.path.join(tmpdir, "mock_test_result.json")
        assert os.path.exists(result_file), "Result JSON file not created"
        logger.info(f"  ✓ Result file created: {result_file}")

        # Verify posterior statistics (should be close to N(0, 1) for each dimension)
        logger.info("\nPosterior statistics (should be ~N(0, 1) for each dimension):")
        for i in range(5):
            mean = np.mean(posterior_samples[:, i])
            std = np.std(posterior_samples[:, i])
            logger.info(f"  Dimension {i}: mean = {mean:.3f}, std = {std:.3f}")

        # Rough sanity checks (allowing for sampling variance)
        for i in range(5):
            mean = np.mean(posterior_samples[:, i])
            std = np.std(posterior_samples[:, i])
            assert abs(mean) < 0.5, f"Mean too far from 0 for dimension {i}: {mean}"
            assert 0.5 < std < 1.5, f"Std too far from 1 for dimension {i}: {std}"

    logger.info("\n" + "=" * 70)
    logger.info("✓ All tests passed!")
    logger.info("=" * 70)


if __name__ == "__main__":
    test_sharpy_mock_likelihood()
