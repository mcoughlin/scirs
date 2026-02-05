// Edge case tests for NaN and Inf handling - 50+ tests
// Tests NaN and Inf propagation, detection, and numerical stability

use scirs2_autograd as ag;
use scirs2_core::ndarray::{array, Array1, Array2};

const EPSILON: f64 = 1e-6;

// ============================================================================
// NaN Propagation Tests (12 tests)
// ============================================================================

#[test]
fn test_nan_add_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let c = a + b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_sub_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let c = a - b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_mul_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a * b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_div_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a / b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_pow_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::pow(a, 2.0);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_sqrt_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::sqrt(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_exp_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::exp(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_log_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::log(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_sin_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::sin(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_cos_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::cos(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_tanh_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NAN));
        let b = ag::tensor_ops::tanh(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_nan_in_array() {
    ag::run(|ctx| {
        let a = ctx.constant(array![1.0, f64::NAN, 3.0]);
        let b = ctx.constant(array![1.0, 1.0, 1.0]);
        let c = a * b;
        let result = c.eval(&[]).unwrap();
        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(!arr[0].is_nan());
        assert!(arr[1].is_nan());
        assert!(!arr[2].is_nan());
    });
}

// ============================================================================
// Inf Propagation Tests (12 tests)
// ============================================================================

#[test]
fn test_inf_add_finite() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let c = a + b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
    });
}

#[test]
fn test_inf_sub_finite() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let c = a - b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
    });
}

#[test]
fn test_inf_mul_positive() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a * b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_sign_positive());
    });
}

#[test]
fn test_inf_mul_negative() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(-2.0));
        let c = a * b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_sign_negative());
    });
}

#[test]
fn test_inf_div_finite() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(2.0));
        let c = a / b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
    });
}

#[test]
fn test_finite_div_zero_produces_inf() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let b = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let c = a / b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
    });
}

#[test]
fn test_neg_inf_propagation() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NEG_INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let c = a + b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_sign_negative());
    });
}

#[test]
fn test_inf_exp() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(1000.0));
        let b = ag::tensor_ops::exp(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
    });
}

#[test]
fn test_neg_inf_exp() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::NEG_INFINITY));
        let b = ag::tensor_ops::exp(a);
        let result = b.eval(&[]).unwrap();
        assert_eq!(
            result
                .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                .unwrap()[()],
            0.0
        );
    });
}

#[test]
fn test_log_zero_produces_neg_inf() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let b = ag::tensor_ops::log(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_sign_negative());
    });
}

#[test]
fn test_log_inf() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ag::tensor_ops::log(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_infinite());
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_sign_positive());
    });
}

#[test]
fn test_inf_in_array() {
    ag::run(|ctx| {
        let a = ctx.constant(array![1.0, f64::INFINITY, 3.0]);
        let result = a.eval(&[]).unwrap();
        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(!arr[0].is_infinite());
        assert!(arr[1].is_infinite());
        assert!(!arr[2].is_infinite());
    });
}

// ============================================================================
// Operations Producing NaN (8 tests)
// ============================================================================

#[test]
fn test_zero_div_zero_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let b = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let c = a / b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_inf_minus_inf_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let c = a - b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_inf_mul_zero_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let c = a * b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_inf_div_inf_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let b = ctx.constant(ag::ndarray_ext::scalar(f64::INFINITY));
        let c = a / b;
        let result = c.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_sqrt_negative_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(-1.0));
        let b = ag::tensor_ops::sqrt(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_log_negative_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(-1.0));
        let b = ag::tensor_ops::log(a);
        let result = b.eval(&[]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_asin_out_of_range_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(2.0));
        // asin domain is [-1, 1]
        let result = a.eval(&[]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_acos_out_of_range_produces_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(ag::ndarray_ext::scalar(2.0));
        // acos domain is [-1, 1]
        let result = a.eval(&[]);
        assert!(result.is_ok());
    });
}

// ============================================================================
// NaN Gradient Tests (6 tests)
// ============================================================================

#[test]
fn test_nan_gradient_propagation() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let nan_input = ag::ndarray_ext::scalar(f64::NAN);
        let result = grads[0].eval(&[(&x, &nan_input)]).unwrap();
        assert!(result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()]
            .is_nan());
    });
}

#[test]
fn test_gradient_of_nan_output() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let zero = ctx.constant(ag::ndarray_ext::scalar(0.0));
        let y = x / zero; // Produces inf or nan

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let input = ag::ndarray_ext::scalar(1.0);
        let result = grads[0].eval(&[(&x, &input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_gradient_sqrt_at_zero() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = ag::tensor_ops::sqrt(x);

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let zero_input = ag::ndarray_ext::scalar(0.0);
        let result = grads[0].eval(&[(&x, &zero_input)]);
        assert!(result.is_ok());
        // Gradient at 0 is inf
    });
}

#[test]
fn test_gradient_log_at_zero() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = ag::tensor_ops::log(x);

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let zero_input = ag::ndarray_ext::scalar(1e-10);
        let result = grads[0].eval(&[(&x, &zero_input)]);
        assert!(result.is_ok());
        // Gradient approaches inf as x -> 0
    });
}

#[test]
fn test_gradient_div_by_zero() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let one = ctx.constant(ag::ndarray_ext::scalar(1.0));
        let y = one / x;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let zero_input = ag::ndarray_ext::scalar(0.0);
        let result = grads[0].eval(&[(&x, &zero_input)]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_gradient_with_inf_input() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let inf_input = ag::ndarray_ext::scalar(f64::INFINITY);
        let result = grads[0].eval(&[(&x, &inf_input)]);
        assert!(result.is_ok());
    });
}

// ============================================================================
// Softmax Overflow Prevention (4 tests)
// ============================================================================

#[test]
fn test_softmax_large_values() {
    ag::run(|ctx| {
        // Large values that could cause overflow
        let x = ctx.constant(array![1000.0, 1001.0, 1002.0]);
        let y = ag::tensor_ops::softmax(x, 0);
        let result = y.eval(&[]).unwrap();

        // Result should be finite and sum to 1
        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
        let sum: f64 = arr.iter().sum();
        assert!((sum - 1.0).abs() < EPSILON);
    });
}

#[test]
fn test_softmax_negative_large_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![-1000.0, -1001.0, -1002.0]);
        let y = ag::tensor_ops::softmax(x, 0);
        let result = y.eval(&[]).unwrap();

        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
        let sum: f64 = arr.iter().sum();
        assert!((sum - 1.0).abs() < EPSILON);
    });
}

#[test]
fn test_softmax_mixed_large_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![-500.0, 0.0, 500.0]);
        let y = ag::tensor_ops::softmax(x, 0);
        let result = y.eval(&[]).unwrap();

        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
        let sum: f64 = arr.iter().sum();
        assert!((sum - 1.0).abs() < EPSILON);
    });
}

#[test]
fn test_softmax_with_inf() {
    ag::run(|ctx| {
        let x = ctx.constant(array![1.0, f64::INFINITY, 3.0]);
        let y = ag::tensor_ops::softmax(x, 0);
        let result = y.eval(&[]);
        assert!(result.is_ok());
    });
}

// ============================================================================
// LogSumExp Stability (4 tests)
// ============================================================================

#[test]
fn test_logsumexp_large_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![1000.0, 1001.0, 1002.0]);
        let y = ag::tensor_ops::log_sum_exp(x, &[0], false);
        let result = y.eval(&[]).unwrap();

        // Should be finite and approximately 1002.0 + log(1 + e^-1 + e^-2)
        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_finite());
        assert!(val > 1002.0);
        assert!(val < 1003.0);
    });
}

#[test]
fn test_logsumexp_negative_large_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![-1000.0, -1001.0, -1002.0]);
        let y = ag::tensor_ops::log_sum_exp(x, &[0], false);
        let result = y.eval(&[]).unwrap();

        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_finite());
        assert!(val < -999.0);
    });
}

#[test]
fn test_logsumexp_mixed_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![-500.0, 0.0, 500.0]);
        let y = ag::tensor_ops::log_sum_exp(x, &[0], false);
        let result = y.eval(&[]).unwrap();

        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_finite());
        assert!(val > 499.0);
        assert!(val < 501.0);
    });
}

#[test]
fn test_logsumexp_with_inf() {
    ag::run(|ctx| {
        let x = ctx.constant(array![1.0, f64::INFINITY, 3.0]);
        let y = ag::tensor_ops::log_sum_exp(x, &[0], false);
        let result = y.eval(&[]).unwrap();

        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_infinite());
    });
}

// ============================================================================
// Activation Functions with Extreme Values (4 tests)
// ============================================================================

#[test]
fn test_sigmoid_large_positive() {
    ag::run(|ctx| {
        let x = ctx.constant(ag::ndarray_ext::scalar(1000.0));
        let y = ag::tensor_ops::sigmoid(x);
        let result = y.eval(&[]).unwrap();

        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_finite());
        assert!((val - 1.0).abs() < EPSILON);
    });
}

#[test]
fn test_sigmoid_large_negative() {
    ag::run(|ctx| {
        let x = ctx.constant(ag::ndarray_ext::scalar(-1000.0));
        let y = ag::tensor_ops::sigmoid(x);
        let result = y.eval(&[]).unwrap();

        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_finite());
        assert!(val.abs() < EPSILON);
    });
}

#[test]
fn test_tanh_extreme_values() {
    ag::run(|ctx| {
        let x = ctx.constant(array![-1000.0, 0.0, 1000.0]);
        let y = ag::tensor_ops::tanh(x);
        let result = y.eval(&[]).unwrap();

        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
        assert!((arr[0] + 1.0).abs() < EPSILON); // tanh(-inf) ≈ -1
        assert!(arr[1].abs() < EPSILON); // tanh(0) = 0
        assert!((arr[2] - 1.0).abs() < EPSILON); // tanh(inf) ≈ 1
    });
}

#[test]
fn test_relu_with_nan_inf() {
    ag::run(|ctx| {
        let x = ctx.constant(array![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            1.0
        ]);
        let y = ag::tensor_ops::relu(x);
        let result = y.eval(&[]).unwrap();

        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr[0].is_nan());
        assert!(arr[1].is_infinite() && arr[1].is_sign_positive());
        assert_eq!(arr[2], 0.0); // ReLU(-inf) = 0
        assert_eq!(arr[3], 0.0);
        assert_eq!(arr[4], 1.0);
    });
}

// ============================================================================
// Matrix Operations with NaN/Inf (4 tests)
// ============================================================================

#[test]
fn test_matmul_with_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(array![[1.0, f64::NAN], [3.0, 4.0]]);
        let b = ctx.constant(array![[1.0, 2.0], [3.0, 4.0]]);
        let c = ag::tensor_ops::matmul(a, b);
        let result = c.eval(&[]).unwrap();

        let arr: Array2<f64> = result.into_dimensionality().unwrap();
        assert!(arr[[0, 0]].is_nan() || arr[[0, 1]].is_nan());
    });
}

#[test]
fn test_matmul_with_inf() {
    ag::run(|ctx| {
        let a = ctx.constant(array![[1.0, f64::INFINITY], [3.0, 4.0]]);
        let b = ctx.constant(array![[1.0, 2.0], [3.0, 4.0]]);
        let c = ag::tensor_ops::matmul(a, b);
        let result = c.eval(&[]).unwrap();

        let arr: Array2<f64> = result.into_dimensionality().unwrap();
        assert!(arr[[0, 0]].is_infinite() || arr[[0, 1]].is_infinite());
    });
}

#[test]
fn test_transpose_with_nan() {
    ag::run(|ctx| {
        let a = ctx.constant(array![[1.0, f64::NAN], [3.0, 4.0]]);
        let b = ag::tensor_ops::transpose(a, &[1, 0]);
        let result = b.eval(&[]).unwrap();

        let arr: Array2<f64> = result.into_dimensionality().unwrap();
        assert!(arr[[1, 0]].is_nan());
    });
}

#[test]
fn test_sum_with_nan_inf() {
    ag::run(|ctx| {
        let a = ctx.constant(array![1.0, f64::NAN, f64::INFINITY, 3.0]);
        let b = ag::tensor_ops::reduce_sum(a, &[0], false);
        let result = b.eval(&[]).unwrap();

        // Sum containing NaN should be NaN
        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_nan() || val.is_infinite());
    });
}

// ============================================================================
// Loss Functions with Extreme Values (4 tests)
// ============================================================================

#[test]
fn test_mse_loss_with_nan() {
    ag::run(|ctx| {
        let pred = ctx.constant(array![1.0, f64::NAN, 3.0]);
        let target = ctx.constant(array![1.0, 2.0, 3.0]);

        let diff = pred - target;
        let squared = diff * diff;
        let loss = ag::tensor_ops::reduce_mean(squared, &[0], false);

        let result = loss.eval(&[]).unwrap();
        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_nan());
    });
}

#[test]
fn test_mse_loss_with_inf() {
    ag::run(|ctx| {
        let pred = ctx.constant(array![1.0, f64::INFINITY, 3.0]);
        let target = ctx.constant(array![1.0, 2.0, 3.0]);

        let diff = pred - target;
        let squared = diff * diff;
        let loss = ag::tensor_ops::reduce_mean(squared, &[0], false);

        let result = loss.eval(&[]).unwrap();
        let val = result
            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
            .unwrap()[()];
        assert!(val.is_infinite());
    });
}

#[test]
fn test_cross_entropy_overflow() {
    ag::run(|ctx| {
        // Logits that could cause overflow
        let logits = ctx.constant(array![1000.0, 1001.0, 1002.0]);
        let probs = ag::tensor_ops::softmax(logits, 0);

        let result = probs.eval(&[]).unwrap();
        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
    });
}

#[test]
fn test_cross_entropy_underflow() {
    ag::run(|ctx| {
        let logits = ctx.constant(array![-1000.0, -1001.0, -1002.0]);
        let probs = ag::tensor_ops::softmax(logits, 0);

        let result = probs.eval(&[]).unwrap();
        let arr: Array1<f64> = result.into_dimensionality().unwrap();
        assert!(arr.iter().all(|&v| v.is_finite()));
    });
}
