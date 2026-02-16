#!/usr/bin/env python3
"""
Integration test for sharpy with jim's prior/transform infrastructure.
Tests parameter extraction and function wrappers without requiring GW data.
"""
import jax
import jax.numpy as jnp
import numpy as np
import logging

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

jax.config.update("jax_enable_x64", True)


def test_prior_extraction():
    """Test extracting bounds from jim's CompositePrior structure."""
    logger.info("=" * 70)
    logger.info("Test 1: Prior Bounds Extraction")
    logger.info("=" * 70)

    # Import jim's prior classes
    from jimgw.core.prior import UniformPrior, SinePrior, CosinePrior, PowerLawPrior, CombinePrior

    # Create a mock prior similar to GW parameter estimation
    # This mimics the structure used in jim-catalogue
    priors = [
        UniformPrior(xmin=10.0, xmax=80.0, parameter_names=['M_c']),           # Chirp mass
        UniformPrior(xmin=0.125, xmax=1.0, parameter_names=['q']),             # Mass ratio
        UniformPrior(xmin=-1.0, xmax=1.0, parameter_names=['s1_z']),           # Spin 1 z
        UniformPrior(xmin=-1.0, xmax=1.0, parameter_names=['s2_z']),           # Spin 2 z
        UniformPrior(xmin=0.0, xmax=2*np.pi, parameter_names=['phi_jl']),      # Spin angle (periodic)
        UniformPrior(xmin=0.0, xmax=2*np.pi, parameter_names=['phi_12']),      # Spin angle (periodic)
        CosinePrior(parameter_names=['theta_jn']),                             # Inclination
        UniformPrior(xmin=0.0, xmax=np.pi, parameter_names=['psi']),           # Polarization (periodic)
        UniformPrior(xmin=0.0, xmax=2*np.pi, parameter_names=['phase_c']),     # Phase (periodic)
        PowerLawPrior(xmin=100.0, xmax=2000.0, alpha=2.0, parameter_names=['d_L']),  # Distance
        UniformPrior(xmin=-0.1, xmax=0.1, parameter_names=['t_c']),            # Time
        UniformPrior(xmin=0.0, xmax=2*np.pi, parameter_names=['ra']),          # RA (periodic)
        SinePrior(parameter_names=['dec']),                                    # Declination
    ]

    prior = CombinePrior(priors)

    logger.info(f"Number of parameters: {len(prior.parameter_names)}")
    logger.info(f"Parameter names: {prior.parameter_names}")

    # Extract bounds (this is what sharpy.py does)
    prior_bounds = np.array([[p.xmin, p.xmax] for p in prior.base_prior])

    logger.info(f"\nExtracted bounds shape: {prior_bounds.shape}")
    logger.info("\nBounds for each parameter:")
    for i, name in enumerate(prior.parameter_names):
        logger.info(f"  {name:12s}: [{prior_bounds[i, 0]:8.3f}, {prior_bounds[i, 1]:8.3f}]")

    # Verify bounds are correct
    assert prior_bounds.shape == (13, 2), f"Expected (13, 2), got {prior_bounds.shape}"
    assert prior_bounds[0, 0] == 10.0, "M_c lower bound incorrect"
    assert prior_bounds[0, 1] == 80.0, "M_c upper bound incorrect"

    # Check that SinePrior and CosinePrior have correct default bounds
    theta_jn_idx = prior.parameter_names.index('theta_jn')
    assert prior_bounds[theta_jn_idx, 0] == -np.pi/2, "theta_jn lower bound incorrect"
    assert prior_bounds[theta_jn_idx, 1] == np.pi/2, "theta_jn upper bound incorrect"

    dec_idx = prior.parameter_names.index('dec')
    assert prior_bounds[dec_idx, 0] == 0.0, "dec lower bound incorrect"
    assert prior_bounds[dec_idx, 1] == np.pi, "dec upper bound incorrect"

    logger.info("\n✓ Prior bounds extraction successful!")
    return prior, prior_bounds


def test_periodic_mapping(prior):
    """Test mapping periodic parameters to boundary conditions array."""
    logger.info("\n" + "=" * 70)
    logger.info("Test 2: Periodic Boundary Conditions Mapping")
    logger.info("=" * 70)

    # Mock periodic_info (this comes from config in real usage)
    periodic_info = {
        'periodic_params': ['phi_jl', 'phi_12', 'psi', 'phase_c', 'ra'],
        'periods': {
            'phi_jl': 2*np.pi,
            'phi_12': 2*np.pi,
            'psi': np.pi,
            'phase_c': 2*np.pi,
            'ra': 2*np.pi,
        }
    }

    # Create boundary_conditions array (this is what sharpy.py does)
    param_names = prior.parameter_names
    periodic_set = set(periodic_info['periodic_params'])
    boundary_conditions = np.array([1 if name in periodic_set else 0 for name in param_names])

    logger.info(f"\nPeriodic parameters: {periodic_info['periodic_params']}")
    logger.info(f"\nBoundary conditions array:")
    for i, name in enumerate(param_names):
        bc_type = "periodic" if boundary_conditions[i] == 1 else "reflective"
        logger.info(f"  {name:12s}: {boundary_conditions[i]} ({bc_type})")

    # Verify
    assert boundary_conditions[param_names.index('phi_jl')] == 1, "phi_jl should be periodic"
    assert boundary_conditions[param_names.index('ra')] == 1, "ra should be periodic"
    assert boundary_conditions[param_names.index('M_c')] == 0, "M_c should be reflective"
    assert boundary_conditions[param_names.index('q')] == 0, "q should be reflective"

    logger.info("\n✓ Periodic boundary mapping successful!")
    return boundary_conditions


def test_function_wrappers(prior, prior_bounds):
    """Test creating sharpy-compatible function wrappers using common_config."""
    logger.info("\n" + "=" * 70)
    logger.info("Test 3: Function Wrapper Creation")
    logger.info("=" * 70)

    param_names = prior.parameter_names
    n_dims = len(param_names)
    
    # Import the common_config function (requires adding scripts/analysis/jim to path)
    import sys
    import os
    scripts_dir = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'analysis', 'jim')
    sys.path.insert(0, scripts_dir)
    from common_config import create_sharpy_functions
    
    # Create mock likelihood (for testing, we don't need actual GW likelihood)
    class MockLikelihood:
        def evaluate(self, params, data):
            # Simple Gaussian likelihood for testing
            return -0.5 * sum((params[k] - 0.5)**2 for k in params.keys())
    
    mock_likelihood = MockLikelihood()
    sample_transforms = []  # No sample transforms for this test
    likelihood_transforms = []  # No likelihood transforms for this test
    
    # Use the function from common_config
    sharpy_prior_fn, sharpy_likelihood_fn = create_sharpy_functions(
        prior, mock_likelihood, sample_transforms, likelihood_transforms
    )

    # JIT compile
    prior_fn = jax.jit(sharpy_prior_fn)
    likelihood_fn = jax.jit(sharpy_likelihood_fn)

    # Verify we can extract bounds directly from prior
    extracted_bounds = np.array([[p.xmin, p.xmax] for p in prior.base_prior])
    assert np.allclose(extracted_bounds, prior_bounds), "Bounds mismatch"
    logger.info(f"✓ Extracted bounds match expected bounds")

    # Test with a sample
    logger.info("\nTesting prior function wrapper...")
    test_sample = np.array([
        35.0,      # M_c (within [10, 80])
        0.5,       # q (within [0.125, 1])
        0.0,       # s1_z
        0.0,       # s2_z
        1.0,       # phi_jl
        1.0,       # phi_12
        0.0,       # theta_jn (cos prior)
        0.5,       # psi
        1.0,       # phase_c
        500.0,     # d_L (power law prior)
        0.0,       # t_c
        1.0,       # ra
        1.57,      # dec (sine prior)
    ])

    log_prob = prior_fn(test_sample)
    logger.info(f"  Sample: {test_sample[:5]}... (showing first 5 params)")
    logger.info(f"  Log probability: {log_prob:.6f}")

    # Should be finite (not -inf) for valid sample
    assert jnp.isfinite(log_prob), "Log probability should be finite for valid sample"

    # Test with out-of-bounds sample (should return -inf)
    oob_sample = test_sample.copy()
    oob_sample[0] = 150.0  # M_c out of bounds
    log_prob_oob = prior_fn(oob_sample)
    logger.info(f"\n  Out-of-bounds sample (M_c=150): {log_prob_oob}")
    assert jnp.isinf(log_prob_oob) and log_prob_oob < 0, "Should return -inf for out-of-bounds"

    # Test likelihood
    logger.info("\nTesting likelihood function wrapper...")
    log_like = likelihood_fn(test_sample)
    logger.info(f"  Log likelihood: {log_like:.6f}")
    assert jnp.isfinite(log_like), "Log likelihood should be finite"

    logger.info("\n✓ Function wrappers working correctly!")
    return prior_fn, likelihood_fn


def test_array_pytree_conversion(prior):
    """Test conversion between arrays and pytree dicts."""
    logger.info("\n" + "=" * 70)
    logger.info("Test 4: Array ↔ Pytree Conversion")
    logger.info("=" * 70)

    param_names = prior.parameter_names

    # Sample from prior (returns pytree dict)
    key = jax.random.PRNGKey(42)
    samples_dict = prior.sample(key, 10)  # 10 samples

    logger.info(f"\nSampled 10 samples from prior")
    logger.info(f"Sample dict keys: {list(samples_dict.keys())[:5]}... (showing first 5)")

    # Convert to array format (for sharpy)
    samples_array = np.column_stack([samples_dict[name] for name in param_names])
    logger.info(f"Converted to array shape: {samples_array.shape}")
    assert samples_array.shape == (10, len(param_names)), "Shape mismatch"

    # Convert back to dict
    samples_dict_back = {name: samples_array[:, i] for i, name in enumerate(param_names)}

    # Verify round-trip
    for name in param_names:
        assert np.allclose(samples_dict[name], samples_dict_back[name]), f"Mismatch for {name}"

    logger.info("✓ Round-trip conversion successful!")


def test_sharpy_import():
    """Test that sharpy.py can be imported without errors."""
    logger.info("\n" + "=" * 70)
    logger.info("Test 5: Import sharpy.py Module")
    logger.info("=" * 70)

    try:
        from samplers import sharpy
        logger.info("✓ sharpy.py imported successfully!")
        logger.info(f"  run_sharpy function available: {hasattr(sharpy, 'run_sharpy')}")
        assert hasattr(sharpy, 'run_sharpy'), "run_sharpy function not found"
    except ImportError as e:
        logger.error(f"Import failed: {e}")
        raise


def main():
    """Run all integration tests."""
    logger.info("\n" + "=" * 70)
    logger.info("SHARPY INTEGRATION TESTS (No GW Data Required)")
    logger.info("=" * 70)

    try:
        # Test 1: Prior extraction
        prior, prior_bounds = test_prior_extraction()

        # Test 2: Periodic mapping
        boundary_conditions = test_periodic_mapping(prior)

        # Test 3: Function wrappers
        prior_fn, likelihood_fn = test_function_wrappers(prior, prior_bounds)

        # Test 4: Array/pytree conversion
        test_array_pytree_conversion(prior)

        # Test 5: Import sharpy.py
        test_sharpy_import()

        logger.info("\n" + "=" * 70)
        logger.info("✓ ALL INTEGRATION TESTS PASSED!")
        logger.info("=" * 70)
        logger.info("\nThe sharpy integration is ready to use with real GW data.")
        logger.info("Next step: Run on GW150914_095045 when data is available.")

    except Exception as e:
        logger.error("\n" + "=" * 70)
        logger.error("TEST FAILED")
        logger.error("=" * 70)
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
