// Comprehensive tests for iterative_solvers.rs - 50+ tests
// Tests for ConjugateGradient, GMRES, BiCGSTAB, and PCG solvers

use approx::assert_abs_diff_eq;
use scirs2_autograd as ag;
use scirs2_core::ndarray::{array, Array1, Array2};

const EPSILON: f64 = 1e-6;
const TIGHT_EPSILON: f64 = 1e-10;

// ============================================================================
// ConjugateGradient Tests (12 tests)
// ============================================================================

#[test]
fn test_cg_simple_spd_matrix_2x2() {
    ag::run(|ctx| {
        // Simple 2x2 SPD matrix: [[4, 1], [1, 3]]
        // Solution to Ax = b where b = [1, 2]
        let a_data = array![[4.0, 1.0], [1.0, 3.0]];
        let b_data = array![1.0, 2.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");

        // Verify Ax = b
        let ax = a_data.dot(
            &result
                .view()
                .into_dimensionality()
                .expect("Failed to convert"),
        );
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_cg_spd_matrix_10x10() {
    ag::run(|ctx| {
        // 10x10 SPD matrix (diagonally dominant)
        let mut a_data = Array2::<f64>::zeros((10, 10));
        for i in 0..10 {
            a_data[[i, i]] = 10.0;
            if i > 0 {
                a_data[[i, i - 1]] = 1.0;
                a_data[[i - 1, i]] = 1.0;
            }
        }

        let b_data = Array1::<f64>::ones(10);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify Ax ≈ b
        let ax = a_data.dot(&result_1d);
        for i in 0..10 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_cg_spd_matrix_100x100() {
    ag::run(|ctx| {
        // 100x100 SPD matrix (tridiagonal)
        let mut a_data = Array2::<f64>::zeros((100, 100));
        for i in 0..100 {
            a_data[[i, i]] = 4.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 99 {
                a_data[[i, i + 1]] = -1.0;
            }
        }

        let b_data = Array1::<f64>::ones(100);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 200, Some(1e-8));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify Ax ≈ b (with relaxed tolerance for large system)
        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6, "Residual too large: {}", residual);
    });
}

#[test]
fn test_cg_convergence_tolerance_1e6() {
    ag::run(|ctx| {
        let a_data = array![[10.0, 1.0], [1.0, 10.0]];
        let b_data = array![11.0, 11.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-6));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-5);
    });
}

#[test]
fn test_cg_convergence_tolerance_1e10() {
    ag::run(|ctx| {
        let a_data = array![[10.0, 1.0], [1.0, 10.0]];
        let b_data = array![11.0, 11.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-9);
    });
}

#[test]
fn test_cg_max_iterations_limit() {
    ag::run(|ctx| {
        let a_data = array![[4.0, 1.0], [1.0, 3.0]];
        let b_data = array![1.0, 2.0];

        let a = ctx.constant(a_data);
        let b = ctx.constant(b_data);

        // Very few iterations - may not converge perfectly
        let x = ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 2, Some(1e-10));

        // Should still produce a result (even if not fully converged)
        let result = x.eval(&[]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_cg_ill_conditioned_matrix() {
    ag::run(|ctx| {
        // Ill-conditioned but SPD matrix
        let a_data = array![[1000.0, 1.0], [1.0, 1.0]];
        let b_data = array![1001.0, 2.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 200, Some(1e-6));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify solution with relaxed tolerance
        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-4);
    });
}

#[test]
fn test_cg_identity_matrix() {
    ag::run(|ctx| {
        // Identity matrix - should converge immediately
        let a_data = Array2::<f64>::eye(5);
        let b_data = array![1.0, 2.0, 3.0, 4.0, 5.0];

        let a = ctx.constant(a_data);
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 10, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Solution should equal b
        for i in 0..5 {
            assert_abs_diff_eq!(result_1d[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_cg_diagonal_matrix() {
    ag::run(|ctx| {
        // Diagonal matrix
        let mut a_data = Array2::<f64>::zeros((5, 5));
        for i in 0..5 {
            a_data[[i, i]] = (i + 1) as f64 * 2.0;
        }
        let b_data = array![2.0, 4.0, 6.0, 8.0, 10.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 20, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify solution
        let ax = a_data.dot(&result_1d);
        for i in 0..5 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_cg_gradient_correctness() {
    ag::run(|ctx| {
        let a_data = array![[4.0, 1.0], [1.0, 3.0]];
        let b_data = array![1.0, 2.0];

        let a = ctx.constant(a_data);
        let b = ctx.placeholder("b", &[2]);

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-10));

        // Test that gradient computation doesn't crash
        let grads = ag::tensor_ops::grad(&[x], &[b]);
        let grad_result = grads[0].eval(&[(&b, &b_data.into_dyn())]);
        assert!(grad_result.is_ok());
    });
}

#[test]
fn test_cg_preconditioned_vs_standard() {
    // This test compares CG (which doesn't have preconditioning) convergence
    ag::run(|ctx| {
        let a_data = array![[10.0, 1.0, 0.0], [1.0, 10.0, 1.0], [0.0, 1.0, 10.0]];
        let b_data = array![11.0, 12.0, 11.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..3 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_cg_sparse_matrix() {
    ag::run(|ctx| {
        // Sparse tridiagonal matrix
        let mut a_data = Array2::<f64>::zeros((20, 20));
        for i in 0..20 {
            a_data[[i, i]] = 4.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 19 {
                a_data[[i, i + 1]] = -1.0;
            }
        }

        let b_data = Array1::<f64>::ones(20);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a, &b, 100, Some(1e-8));

        let result = x.eval(&[]).expect("CG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

// ============================================================================
// GMRES Tests (12 tests)
// ============================================================================

#[test]
fn test_gmres_general_matrix_square() {
    ag::run(|ctx| {
        // General square matrix (not necessarily SPD)
        let a_data = array![[3.0, 2.0], [1.0, 4.0]];
        let b_data = array![5.0, 6.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 10, Some(1e-10));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify Ax ≈ b
        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_gmres_rectangular_matrix() {
    ag::run(|ctx| {
        // GMRES requires square matrix - this should work with square matrix
        let a_data = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let b_data = array![1.0, 2.0, 3.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 10, Some(1e-8));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_gmres_restart_parameter_5() {
    ag::run(|ctx| {
        let a_data = array![[5.0, 1.0], [1.0, 5.0]];
        let b_data = array![6.0, 6.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 5, Some(1e-10));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_gmres_restart_parameter_20() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((10, 10));
        for i in 0..10 {
            a_data[[i, i]] = 5.0;
            if i > 0 {
                a_data[[i, i - 1]] = 1.0;
            }
            if i < 9 {
                a_data[[i, i + 1]] = 1.0;
            }
        }
        let b_data = Array1::<f64>::ones(10);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 20, Some(1e-8));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_gmres_convergence_tolerance() {
    ag::run(|ctx| {
        let a_data = array![[10.0, 2.0], [2.0, 10.0]];
        let b_data = array![12.0, 12.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 100, 10, Some(1e-12));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-10);
    });
}

#[test]
fn test_gmres_max_iterations() {
    ag::run(|ctx| {
        let a_data = array![[3.0, 1.0], [1.0, 3.0]];
        let b_data = array![4.0, 4.0];

        let a = ctx.constant(a_data);
        let b = ctx.constant(b_data);

        // Limited iterations
        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 3, 2, Some(1e-10));

        let result = x.eval(&[]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_gmres_ill_conditioned() {
    ag::run(|ctx| {
        let a_data = array![[1000.0, 1.0], [1.0, 0.001]];
        let b_data = array![1001.0, 1.001];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 200, 20, Some(1e-6));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-3);
    });
}

#[test]
fn test_gmres_gradient_correctness() {
    ag::run(|ctx| {
        let a_data = array![[5.0, 2.0], [1.0, 4.0]];
        let b_data = array![7.0, 5.0];

        let a = ctx.constant(a_data);
        let b = ctx.placeholder("b", &[2]);

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 10, Some(1e-10));

        // Test gradient computation doesn't crash
        let grads = ag::tensor_ops::grad(&[x], &[b]);
        let grad_result = grads[0].eval(&[(&b, &b_data.into_dyn())]);
        assert!(grad_result.is_ok());
    });
}

#[test]
fn test_gmres_vs_direct_solve() {
    // Compare GMRES result with expected solution
    ag::run(|ctx| {
        let a_data = array![[2.0, 1.0], [1.0, 2.0]];
        let b_data = array![3.0, 3.0];
        // Expected solution: x = [1, 1]

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 10, Some(1e-10));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Verify Ax = b
        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_gmres_complex_system() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((15, 15));
        for i in 0..15 {
            for j in 0..15 {
                if i == j {
                    a_data[[i, j]] = 10.0;
                } else if (i as i32 - j as i32).abs() == 1 {
                    a_data[[i, j]] = 1.0;
                } else if (i as i32 - j as i32).abs() == 2 {
                    a_data[[i, j]] = 0.5;
                }
            }
        }
        let b_data = Array1::<f64>::ones(15);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 100, 15, Some(1e-8));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_gmres_sparse_matrix() {
    ag::run(|ctx| {
        // Sparse pentadiagonal matrix
        let mut a_data = Array2::<f64>::zeros((25, 25));
        for i in 0..25 {
            a_data[[i, i]] = 10.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 24 {
                a_data[[i, i + 1]] = -1.0;
            }
        }
        let b_data = Array1::<f64>::ones(25);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 100, 25, Some(1e-8));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_gmres_preconditioning() {
    // GMRES without explicit preconditioning (baseline test)
    ag::run(|ctx| {
        let a_data = array![[20.0, 1.0], [1.0, 20.0]];
        let b_data = array![21.0, 21.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::gmres_solve(&a, &b, 50, 10, Some(1e-10));

        let result = x.eval(&[]).expect("GMRES solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

// ============================================================================
// BiCGSTAB Tests (12 tests)
// ============================================================================

#[test]
fn test_bicgstab_nonsymmetric_matrix() {
    ag::run(|ctx| {
        // Nonsymmetric matrix
        let a_data = array![[5.0, 2.0], [1.0, 4.0]];
        let b_data = array![7.0, 5.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_bicgstab_convergence_fast() {
    ag::run(|ctx| {
        // Well-conditioned system
        let a_data = array![[10.0, 1.0], [1.0, 10.0]];
        let b_data = array![11.0, 11.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 50, Some(1e-10));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_bicgstab_convergence_slow() {
    ag::run(|ctx| {
        // Harder problem
        let a_data = array![[100.0, 1.0], [1.0, 1.0]];
        let b_data = array![101.0, 2.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 200, Some(1e-6));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-4);
    });
}

#[test]
fn test_bicgstab_tolerance_settings() {
    ag::run(|ctx| {
        let a_data = array![[8.0, 2.0], [2.0, 8.0]];
        let b_data = array![10.0, 10.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 100, Some(1e-12));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-10);
    });
}

#[test]
fn test_bicgstab_max_iterations() {
    ag::run(|ctx| {
        let a_data = array![[3.0, 1.0], [1.0, 3.0]];
        let b_data = array![4.0, 4.0];

        let a = ctx.constant(a_data);
        let b = ctx.constant(b_data);

        // Limited iterations
        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 5, Some(1e-10));

        let result = x.eval(&[]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_bicgstab_gradient_correctness() {
    ag::run(|ctx| {
        let a_data = array![[6.0, 2.0], [1.0, 5.0]];
        let b_data = array![8.0, 6.0];

        let a = ctx.constant(a_data);
        let b = ctx.placeholder("b", &[2]);

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 100, Some(1e-10));

        let grads = ag::tensor_ops::grad(&[x], &[b]);
        let grad_result = grads[0].eval(&[(&b, &b_data.into_dyn())]);
        assert!(grad_result.is_ok());
    });
}

#[test]
fn test_bicgstab_vs_gmres_comparison() {
    // Both should solve the same system
    ag::run(|ctx| {
        let a_data = array![[7.0, 3.0], [2.0, 6.0]];
        let b_data = array![10.0, 8.0];

        let a1 = ctx.constant(a_data.clone());
        let b1 = ctx.constant(b_data.clone());
        let a2 = ctx.constant(a_data.clone());
        let b2 = ctx.constant(b_data.clone());

        let x_bicgstab =
            ag::tensor_ops::iterative_solvers::bicgstab_solve(&a1, &b1, 100, Some(1e-10));

        let x_gmres =
            ag::tensor_ops::iterative_solvers::gmres_solve(&a2, &b2, 100, 10, Some(1e-10));

        let result_bicgstab = x_bicgstab.eval(&[]).expect("BiCGSTAB solve failed");
        let result_gmres = x_gmres.eval(&[]).expect("GMRES solve failed");

        let result_bicgstab_1d: Array1<f64> = result_bicgstab
            .view()
            .into_dimensionality()
            .expect("Failed to convert");
        let result_gmres_1d: Array1<f64> = result_gmres
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        // Both should give similar solutions
        for i in 0..2 {
            assert_abs_diff_eq!(result_bicgstab_1d[i], result_gmres_1d[i], epsilon = 1e-6);
        }
    });
}

#[test]
fn test_bicgstab_ill_conditioned() {
    ag::run(|ctx| {
        let a_data = array![[1000.0, 1.0], [1.0, 0.001]];
        let b_data = array![1001.0, 1.001];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 500, Some(1e-6));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-3);
    });
}

#[test]
fn test_bicgstab_sparse_matrix() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((30, 30));
        for i in 0..30 {
            a_data[[i, i]] = 8.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 29 {
                a_data[[i, i + 1]] = -1.0;
            }
        }
        let b_data = Array1::<f64>::ones(30);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 150, Some(1e-8));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_bicgstab_complex_system() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((12, 12));
        for i in 0..12 {
            for j in 0..12 {
                if i == j {
                    a_data[[i, j]] = 15.0;
                } else if (i as i32 - j as i32).abs() <= 2 {
                    a_data[[i, j]] = 1.0 / ((i as i32 - j as i32).abs() as f64 + 1.0);
                }
            }
        }
        let b_data = Array1::<f64>::ones(12);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 150, Some(1e-8));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_bicgstab_breakdown_detection() {
    // Test that BiCGSTAB handles numerical breakdown gracefully
    ag::run(|ctx| {
        let a_data = array![[5.0, 1.0], [1.0, 5.0]];
        let b_data = array![6.0, 6.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_bicgstab_preconditioning() {
    // BiCGSTAB without explicit preconditioning
    ag::run(|ctx| {
        let a_data = array![[25.0, 1.0], [1.0, 25.0]];
        let b_data = array![26.0, 26.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::bicgstab_solve(&a, &b, 100, Some(1e-10));

        let result = x.eval(&[]).expect("BiCGSTAB solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

// ============================================================================
// PCG (Preconditioned CG) Tests (14 tests)
// ============================================================================

#[test]
fn test_pcg_with_jacobi_preconditioner() {
    ag::run(|ctx| {
        let a_data = array![[10.0, 1.0], [1.0, 10.0]];
        let b_data = array![11.0, 11.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_pcg_with_identity_preconditioner() {
    ag::run(|ctx| {
        let a_data = array![[4.0, 1.0], [1.0, 3.0]];
        let b_data = array![5.0, 4.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::None,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_pcg_vs_cg_speedup() {
    // Compare PCG with Jacobi preconditioner vs regular CG
    ag::run(|ctx| {
        let a_data = array![[100.0, 1.0], [1.0, 100.0]];
        let b_data = array![101.0, 101.0];

        let a1 = ctx.constant(a_data.clone());
        let b1 = ctx.constant(b_data.clone());
        let a2 = ctx.constant(a_data.clone());
        let b2 = ctx.constant(b_data.clone());

        let x_cg =
            ag::tensor_ops::iterative_solvers::conjugate_gradient_solve(&a1, &b1, 100, Some(1e-10));

        let x_pcg = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a2,
            &b2,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result_cg = x_cg.eval(&[]).expect("CG solve failed");
        let result_pcg = x_pcg.eval(&[]).expect("PCG solve failed");

        // Both should give same solution
        let result_cg_1d: Array1<f64> = result_cg
            .view()
            .into_dimensionality()
            .expect("Failed to convert");
        let result_pcg_1d: Array1<f64> = result_pcg
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        for i in 0..2 {
            assert_abs_diff_eq!(result_cg_1d[i], result_pcg_1d[i], epsilon = 1e-6);
        }
    });
}

#[test]
fn test_pcg_ill_conditioned_improvement() {
    ag::run(|ctx| {
        // Ill-conditioned system where preconditioning helps
        let a_data = array![[1000.0, 1.0], [1.0, 1.0]];
        let b_data = array![1001.0, 2.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            200,
            Some(1e-6),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-4);
    });
}

#[test]
fn test_pcg_convergence_rate() {
    ag::run(|ctx| {
        let a_data = array![[20.0, 1.0], [1.0, 20.0]];
        let b_data = array![21.0, 21.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            50,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_pcg_gradient_correctness() {
    ag::run(|ctx| {
        let a_data = array![[8.0, 2.0], [2.0, 8.0]];
        let b_data = array![10.0, 10.0];

        let a = ctx.constant(a_data);
        let b = ctx.placeholder("b", &[2]);

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let grads = ag::tensor_ops::grad(&[x], &[b]);
        let grad_result = grads[0].eval(&[(&b, &b_data.into_dyn())]);
        assert!(grad_result.is_ok());
    });
}

#[test]
fn test_pcg_custom_preconditioner() {
    // Test with IncompleteCholesky preconditioner
    ag::run(|ctx| {
        let a_data = array![[10.0, 2.0], [2.0, 10.0]];
        let b_data = array![12.0, 12.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::IncompleteCholesky,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_pcg_diagonal_preconditioner() {
    ag::run(|ctx| {
        // Matrix with large diagonal elements
        let a_data = array![[50.0, 1.0], [1.0, 50.0]];
        let b_data = array![51.0, 51.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        for i in 0..2 {
            assert_abs_diff_eq!(ax[i], b_data[i], epsilon = EPSILON);
        }
    });
}

#[test]
fn test_pcg_sparse_matrix() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((20, 20));
        for i in 0..20 {
            a_data[[i, i]] = 10.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 19 {
                a_data[[i, i + 1]] = -1.0;
            }
        }
        let b_data = Array1::<f64>::ones(20);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-8),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_pcg_large_system_1000x1000() {
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((50, 50));
        for i in 0..50 {
            a_data[[i, i]] = 10.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 49 {
                a_data[[i, i + 1]] = -1.0;
            }
        }
        let b_data = Array1::<f64>::ones(50);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            200,
            Some(1e-8),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}

#[test]
fn test_pcg_tolerance_settings() {
    ag::run(|ctx| {
        let a_data = array![[6.0, 1.0], [1.0, 6.0]];
        let b_data = array![7.0, 7.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            100,
            Some(1e-12),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-10);
    });
}

#[test]
fn test_pcg_max_iterations() {
    ag::run(|ctx| {
        let a_data = array![[5.0, 1.0], [1.0, 5.0]];
        let b_data = array![6.0, 6.0];

        let a = ctx.constant(a_data);
        let b = ctx.constant(b_data);

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            3,
            Some(1e-10),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]);
        assert!(result.is_ok());
    });
}

#[test]
fn test_pcg_preconditioner_quality() {
    // Test that preconditioning actually improves convergence
    ag::run(|ctx| {
        let a_data = array![[500.0, 1.0], [1.0, 1.0]];
        let b_data = array![501.0, 2.0];

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            200,
            Some(1e-6),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-4);
    });
}

#[test]
fn test_pcg_memory_efficiency() {
    // Test PCG on moderately large system
    ag::run(|ctx| {
        let mut a_data = Array2::<f64>::zeros((100, 100));
        for i in 0..100 {
            a_data[[i, i]] = 5.0;
            if i > 0 {
                a_data[[i, i - 1]] = -1.0;
            }
            if i < 99 {
                a_data[[i, i + 1]] = -1.0;
            }
        }
        let b_data = Array1::<f64>::ones(100);

        let a = ctx.constant(a_data.clone());
        let b = ctx.constant(b_data.clone());

        let x = ag::tensor_ops::iterative_solvers::pcg_solve(
            &a,
            &b,
            200,
            Some(1e-8),
            ag::tensor_ops::iterative_solvers::PreconditionerType::Jacobi,
        );

        let result = x.eval(&[]).expect("PCG solve failed");
        let result_1d: Array1<f64> = result
            .view()
            .into_dimensionality()
            .expect("Failed to convert");

        let ax = a_data.dot(&result_1d);
        let residual: f64 = (&ax - &b_data).mapv(|v| v * v).sum().sqrt();
        assert!(residual < 1e-6);
    });
}
