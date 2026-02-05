// Edge case tests for deep computational graphs - 20+ tests
// Tests deep networks, wide networks, and complex DAG structures

use scirs2_autograd as ag;
use scirs2_core::ndarray::Array1;

const EPSILON: f64 = 1e-6;

// ============================================================================
// Deep Sequential Chain Tests (6 tests)
// ============================================================================

#[test]
fn test_deep_chain_10_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Chain 10 operations
        for _ in 0..10 {
            y = y * ctx.constant(ag::ndarray_ext::scalar(1.1));
            y = y + ctx.constant(ag::ndarray_ext::scalar(0.1));
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
        assert!(result
            .unwrap()
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_finite());
    });
}

#[test]
fn test_deep_chain_100_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Chain 100 operations
        for i in 0..100 {
            let scale = 1.0 + (i as f64 * 0.001);
            y = y * ctx.constant(ag::ndarray_ext::scalar(scale));
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_chain_500_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Chain 500 operations (testing memory and stack)
        for i in 0..500 {
            let offset = (i as f64) * 0.0001;
            y = y + ctx.constant(ag::ndarray_ext::scalar(offset));
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_chain_1000_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Chain 1000 operations
        for _ in 0..1000 {
            y = y * ctx.constant(ag::ndarray_ext::scalar(1.0001));
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_chain_with_gradient_100() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Chain 100 operations and compute gradient
        for _ in 0..100 {
            y = y * ctx.constant(ag::ndarray_ext::scalar(1.01));
        }

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let input = ag::ndarray_ext::scalar(1.0);
        let result = grads[0].eval(&[(&x, &input)]);
        assert!(result.is_ok());
        assert!(result
            .unwrap()
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_finite());
    });
}

#[test]
fn test_deep_chain_alternating_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Alternate between different operations
        for i in 0..200 {
            if i % 4 == 0 {
                y = y + ctx.constant(ag::ndarray_ext::scalar(0.01));
            } else if i % 4 == 1 {
                y = y * ctx.constant(ag::ndarray_ext::scalar(1.001));
            } else if i % 4 == 2 {
                y = ag::tensor_ops::tanh(y);
            } else {
                y = ag::tensor_ops::relu(y);
            }
        }

        let input = ag::ndarray_ext::scalar(0.5);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

// ============================================================================
// Deep Network Tests (6 tests)
// ============================================================================

#[test]
fn test_deep_network_10_layers() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[5]);
        let mut y = x;

        // 10-layer network
        for _ in 0..10 {
            y = ag::tensor_ops::relu(y);
            y = y * ctx.constant(Array1::from_vec(vec![1.0; 5]).into_dyn());
        }

        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = y.eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_network_50_layers() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let mut y = x;

        // 50-layer network with normalization
        for i in 0..50 {
            y = ag::tensor_ops::tanh(y);
            let scale = 1.0 / (1.0 + (i as f64) * 0.01);
            y = y * ctx.constant(ag::ndarray_ext::scalar(scale));
        }

        let input = Array1::from_vec(vec![0.1, 0.2, 0.3]);
        let result = y.eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_network_100_layers() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[2]);
        let mut y = x;

        // 100-layer network
        for _ in 0..100 {
            y = ag::tensor_ops::sigmoid(y);
            y = y * ctx.constant(Array1::from_vec(vec![0.99, 0.99]).into_dyn());
        }

        let input = Array1::from_vec(vec![1.0, 1.0]);
        let result = y.eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_residual_network() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[4]);
        let mut y = x;

        // Residual connections every 5 layers
        for i in 0..50 {
            let prev = y;
            y = ag::tensor_ops::relu(y);
            y = y * ctx.constant(Array1::from_vec(vec![1.0; 4]).into_dyn());

            if (i + 1) % 5 == 0 {
                // Residual connection
                y = y + prev;
            }
        }

        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let result = y.eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_deep_network_gradient_flow() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let mut y = x;

        // 20-layer network with gradient computation
        for _ in 0..20 {
            y = ag::tensor_ops::tanh(y);
            y = y * ctx.constant(Array1::from_vec(vec![0.98, 0.98, 0.98]).into_dyn());
        }

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let input = Array1::from_vec(vec![0.5, 0.5, 0.5]);
        let result = grads[0].eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());

        // Check for vanishing gradients
        let grad_arr: Array1<f64> = result.unwrap().into_dimensionality().unwrap();
        // Gradients might be small but should not be exactly zero
        assert!(grad_arr.iter().any(|&g| g.abs() > 1e-20));
    });
}

#[test]
fn test_deep_network_numerical_stability() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[2]);
        let mut y = x;

        // Deep network testing numerical stability
        for i in 0..100 {
            // Use operations that maintain stability
            y = ag::tensor_ops::tanh(y);
            if i % 10 == 0 {
                // Periodic normalization
                y = y * ctx.constant(Array1::from_vec(vec![0.5, 0.5]).into_dyn());
            }
        }

        let input = Array1::from_vec(vec![1.0, 1.0]);
        let result = y.eval(&[(&x, &input.into_dyn())]);
        assert!(result.is_ok());

        let arr: Array1<f64> = result.unwrap().into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
    });
}

// ============================================================================
// Wide Network Tests (4 tests)
// ============================================================================

#[test]
fn test_wide_network_10_branches() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Create 10 parallel branches
        let mut branches = Vec::new();
        for i in 0..10 {
            let scale = 1.0 + (i as f64) * 0.1;
            let branch = x * ctx.constant(ag::ndarray_ext::scalar(scale));
            branches.push(branch);
        }

        // Sum all branches
        let mut y = branches[0];
        for branch in &branches[1..] {
            y = y + *branch;
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_wide_network_50_branches() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Create 50 parallel branches
        let mut branches = Vec::new();
        for i in 0..50 {
            let scale = 1.0 + (i as f64) * 0.01;
            let branch = x * ctx.constant(ag::ndarray_ext::scalar(scale));
            let branch = ag::tensor_ops::sigmoid(branch);
            branches.push(branch);
        }

        // Average all branches
        let mut y = branches[0];
        for branch in &branches[1..] {
            y = y + *branch;
        }
        y = y * ctx.constant(ag::ndarray_ext::scalar(1.0 / 50.0));

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_wide_network_100_branches() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Create 100 parallel branches (testing memory)
        let mut branches = Vec::new();
        for i in 0..100 {
            let offset = (i as f64) * 0.01;
            let branch = x + ctx.constant(ag::ndarray_ext::scalar(offset));
            branches.push(branch);
        }

        // Max pooling across branches
        let mut y = branches[0];
        for branch in &branches[1..] {
            y = ag::tensor_ops::maximum(y, *branch);
        }

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_wide_network_gradient_accumulation() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Create branches with gradient computation
        let mut branches = Vec::new();
        for i in 0..20 {
            let scale = 1.0 + (i as f64) * 0.05;
            let branch = x * ctx.constant(ag::ndarray_ext::scalar(scale));
            branches.push(branch);
        }

        let mut y = branches[0];
        for branch in &branches[1..] {
            y = y + *branch;
        }

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let input = ag::ndarray_ext::scalar(1.0);
        let result = grads[0].eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

// ============================================================================
// Complex DAG Structure Tests (4 tests)
// ============================================================================

#[test]
fn test_diamond_dag() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Diamond pattern
        let a = x * ctx.constant(ag::ndarray_ext::scalar(2.0));
        let b = x * ctx.constant(ag::ndarray_ext::scalar(3.0));
        let c = a + b;
        let d = a - b;
        let y = c * d;

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_complex_dag_multiple_paths() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Multiple paths from input to output
        let a = x + ctx.constant(ag::ndarray_ext::scalar(1.0));
        let b = x * ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a + b;
        let d = a * b;
        let e = c + d;
        let f = c * d;
        let y = e + f;

        let input = ag::ndarray_ext::scalar(1.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_dag_with_shared_subgraphs() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Shared computation
        let shared = x * x;
        let a = shared + ctx.constant(ag::ndarray_ext::scalar(1.0));
        let b = shared * ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = shared - ctx.constant(ag::ndarray_ext::scalar(0.5));

        let y = a + b + c;

        let input = ag::ndarray_ext::scalar(2.0);
        let result = y.eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_dag_gradient_with_multiple_paths() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);

        // Complex DAG with gradient computation
        let a = x * x;
        let b = x * ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a + b;
        let d = a * b;
        let y = c + d;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let input = ag::ndarray_ext::scalar(3.0);
        let result = grads[0].eval(&[(&x, &input)]);
        assert!(result.is_ok());

        // Verify gradient is computed correctly
        let grad_val = result
            .unwrap()
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(grad_val.is_finite());
        assert!(grad_val.abs() > EPSILON);
    });
}
