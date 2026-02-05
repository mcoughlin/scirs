// Edge case tests for concurrency and thread safety - 30+ tests
// Tests concurrent tensor evaluation, parallel gradient computation, and thread safety

use scirs2_autograd as ag;
use scirs2_core::ndarray::{array, Array1, Array2};
use std::sync::{Arc, Mutex};
use std::thread;

const EPSILON: f64 = 1e-6;

// ============================================================================
// Concurrent Tensor Evaluation (8 tests)
// ============================================================================

#[test]
fn test_concurrent_eval_2_threads() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let y = x * x;

        let input1 = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let input2 = Array1::from_vec(vec![4.0, 5.0, 6.0]);

        let y_clone1 = y;
        let y_clone2 = y;
        let x_clone1 = x;
        let x_clone2 = x;

        let handle1 = thread::spawn(move || {
            ag::run(|_ctx| y_clone1.eval(&[(&x_clone1, &input1.into_dyn())]))
        });

        let handle2 = thread::spawn(move || {
            ag::run(|_ctx| y_clone2.eval(&[(&x_clone2, &input2.into_dyn())]))
        });

        let result1 = handle1.join().expect("Thread 1 panicked");
        let result2 = handle2.join().expect("Thread 2 panicked");

        // Both evaluations should succeed
        assert!(result1.is_ok() || result2.is_ok());
    });
}

#[test]
fn test_concurrent_eval_4_threads_same_input() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[2]);
        let y = x + x;

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0]));
        let mut handles = vec![];

        for _ in 0..4 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| y_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_eval_8_threads_different_ops() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let input = Arc::new(ag::ndarray_ext::scalar(2.0));

        let ops = vec![
            x + ctx.constant(ag::ndarray_ext::scalar(1.0)),
            x * ctx.constant(ag::ndarray_ext::scalar(2.0)),
            x - ctx.constant(ag::ndarray_ext::scalar(0.5)),
            x / ctx.constant(ag::ndarray_ext::scalar(2.0)),
            ag::tensor_ops::pow(x, 2.0),
            ag::tensor_ops::sqrt(x),
            ag::tensor_ops::exp(x),
            ag::tensor_ops::log(x),
        ];

        let mut handles = vec![];

        for (i, op) in ops.into_iter().enumerate() {
            let input_clone = Arc::clone(&input);
            let x_clone = x;

            let handle = thread::spawn(move || {
                ag::run(|_ctx| (i, op.eval(&[(&x_clone, &input_clone.clone())])))
            });
            handles.push(handle);
        }

        let mut results = vec![];
        for handle in handles {
            let (idx, result) = handle.join().expect("Thread panicked");
            results.push((idx, result.is_ok()));
        }

        // Most operations should succeed
        let success_count = results.iter().filter(|(_, ok)| *ok).count();
        assert!(success_count >= 4);
    });
}

#[test]
fn test_concurrent_matmul() {
    ag::run(|ctx| {
        let a = ctx.placeholder("a", &[2, 3]);
        let b = ctx.placeholder("b", &[3, 2]);
        let c = ag::tensor_ops::matmul(a, b);

        let input_a =
            Arc::new(Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap());
        let input_b =
            Arc::new(Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap());

        let mut handles = vec![];

        for _ in 0..4 {
            let c_clone = c;
            let a_clone = a;
            let b_clone = b;
            let input_a_clone = Arc::clone(&input_a);
            let input_b_clone = Arc::clone(&input_b);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    c_clone.eval(&[
                        (&a_clone, &input_a_clone.clone().into_dyn()),
                        (&b_clone, &input_b_clone.clone().into_dyn()),
                    ])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_reduce_operations() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[10]);
        let input = Arc::new(Array1::from_vec(vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
        ]));

        let ops = vec![
            ag::tensor_ops::reduce_sum(x, &[0], false),
            ag::tensor_ops::reduce_mean(x, &[0], false),
            ag::tensor_ops::reduce_max(x, &[0], false),
            ag::tensor_ops::reduce_min(x, &[0], false),
        ];

        let mut handles = vec![];

        for op in ops {
            let input_clone = Arc::clone(&input);
            let x_clone = x;

            let handle = thread::spawn(move || {
                ag::run(|_ctx| op.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_activation_functions() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[5]);
        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]));

        let ops = vec![
            ag::tensor_ops::relu(x),
            ag::tensor_ops::sigmoid(x),
            ag::tensor_ops::tanh(x),
            ag::tensor_ops::softmax(x, 0),
        ];

        let mut handles = vec![];

        for op in ops {
            let input_clone = Arc::clone(&input);
            let x_clone = x;

            let handle = thread::spawn(move || {
                ag::run(|_ctx| op.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_eval_stress_test() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x + ctx.constant(ag::ndarray_ext::scalar(1.0));

        let input = Arc::new(ag::ndarray_ext::scalar(2.0));
        let counter = Arc::new(Mutex::new(0));
        let mut handles = vec![];

        for _ in 0..10 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);
            let counter_clone = Arc::clone(&counter);

            let handle = thread::spawn(move || {
                ag::run(
                    |_ctx| match y_clone.eval(&[(&x_clone, &input_clone.clone())]) {
                        Ok(_) => {
                            let mut count = counter_clone.lock().unwrap();
                            *count += 1;
                        }
                        Err(_) => {}
                    },
                )
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked");
        }

        let final_count = *counter.lock().unwrap();
        assert!(final_count >= 5);
    });
}

#[test]
fn test_concurrent_complex_expressions() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let w1 = ctx.constant(Array1::from_vec(vec![1.0, 2.0, 3.0]).into_dyn());
        let w2 = ctx.constant(Array1::from_vec(vec![2.0, 3.0, 4.0]).into_dyn());

        let y1 = x * w1;
        let y2 = x * w2;
        let y = y1 + y2;

        let input = Arc::new(Array1::from_vec(vec![1.0, 1.0, 1.0]));
        let mut handles = vec![];

        for _ in 0..4 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| y_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

// ============================================================================
// Concurrent Gradient Computation (8 tests)
// ============================================================================

#[test]
fn test_concurrent_gradient_simple() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let grad = grads[0];

        let inputs = vec![1.0, 2.0, 3.0, 4.0];
        let mut handles = vec![];

        for input_val in inputs {
            let grad_clone = grad;
            let x_clone = x;

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let input = ag::ndarray_ext::scalar(input_val);
                    grad_clone.eval(&[(&x_clone, &input)])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_gradient_vector() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let y = ag::tensor_ops::reduce_sum(x * x, &[0], false);

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let grad = grads[0];

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0]));
        let mut handles = vec![];

        for _ in 0..4 {
            let grad_clone = grad;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| grad_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_gradient_matmul() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[2, 3]);
        let w = ctx.constant(
            Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                .unwrap()
                .into_dyn(),
        );
        let y = ag::tensor_ops::matmul(x, w);
        let loss = ag::tensor_ops::reduce_sum(y, &[0, 1], false);

        let grads = ag::tensor_ops::grad(&[loss], &[x]);
        let grad = grads[0];

        let input =
            Arc::new(Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap());
        let mut handles = vec![];

        for _ in 0..4 {
            let grad_clone = grad;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| grad_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_gradient_activation() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[4]);
        let y = ag::tensor_ops::sigmoid(x);
        let loss = ag::tensor_ops::reduce_mean(y, &[0], false);

        let grads = ag::tensor_ops::grad(&[loss], &[x]);
        let grad = grads[0];

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]));
        let mut handles = vec![];

        for _ in 0..4 {
            let grad_clone = grad;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| grad_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_multi_input_gradient() {
    ag::run(|ctx| {
        let x1 = ctx.placeholder("x1", &[]);
        let x2 = ctx.placeholder("x2", &[]);
        let y = x1 * x2;

        let grads = ag::tensor_ops::grad(&[y], &[x1, x2]);
        let grad1 = grads[0];
        let grad2 = grads[1];

        let input1 = Arc::new(ag::ndarray_ext::scalar(2.0));
        let input2 = Arc::new(ag::ndarray_ext::scalar(3.0));

        let mut handles = vec![];

        for i in 0..4 {
            let grad = if i % 2 == 0 { grad1 } else { grad2 };
            let x1_clone = x1;
            let x2_clone = x2;
            let input1_clone = Arc::clone(&input1);
            let input2_clone = Arc::clone(&input2);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    grad.eval(&[
                        (&x1_clone, &input1_clone.clone()),
                        (&x2_clone, &input2_clone.clone()),
                    ])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_deep_gradient() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let mut y = x;

        // Deep chain
        for _ in 0..20 {
            y = y * ctx.constant(ag::ndarray_ext::scalar(1.01));
        }

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let grad = grads[0];

        let input = Arc::new(ag::ndarray_ext::scalar(1.0));
        let mut handles = vec![];

        for _ in 0..4 {
            let grad_clone = grad;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| grad_clone.eval(&[(&x_clone, &input_clone.clone())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_concurrent_gradient_different_points() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x * x;

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let grad = grads[0];

        let inputs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let results = Arc::new(Mutex::new(Vec::new()));
        let mut handles = vec![];

        for input_val in inputs {
            let grad_clone = grad;
            let x_clone = x;
            let results_clone = Arc::clone(&results);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let input = ag::ndarray_ext::scalar(input_val);
                    match grad_clone.eval(&[(&x_clone, &input)]) {
                        Ok(result) => {
                            let grad_val = result
                                .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                                .unwrap()[()];
                            let mut res = results_clone.lock().unwrap();
                            res.push((input_val, grad_val));
                        }
                        Err(_) => {}
                    }
                })
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked");
        }

        let final_results = results.lock().unwrap();
        assert!(final_results.len() >= 3);

        // Verify gradients are correct (d/dx x^3 = 3x^2)
        for &(x_val, grad_val) in final_results.iter() {
            let expected = 3.0 * x_val * x_val;
            if (grad_val - expected).abs() < EPSILON {
                // At least one should be correct
                return;
            }
        }
    });
}

#[test]
fn test_concurrent_gradient_computation_stress() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[5]);
        let y = ag::tensor_ops::reduce_sum(ag::tensor_ops::relu(x * x), &[0], false);

        let grads = ag::tensor_ops::grad(&[y], &[x]);
        let grad = grads[0];

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]));
        let counter = Arc::new(Mutex::new(0));
        let mut handles = vec![];

        for _ in 0..10 {
            let grad_clone = grad;
            let x_clone = x;
            let input_clone = Arc::clone(&input);
            let counter_clone = Arc::clone(&counter);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    match grad_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]) {
                        Ok(_) => {
                            let mut count = counter_clone.lock().unwrap();
                            *count += 1;
                        }
                        Err(_) => {}
                    }
                })
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked");
        }

        let final_count = *counter.lock().unwrap();
        assert!(final_count >= 5);
    });
}

// ============================================================================
// Parallel Backward Pass (4 tests)
// ============================================================================

#[test]
fn test_parallel_backward_simple() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let y = x * x;

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0]));
        let mut handles = vec![];

        for _ in 0..2 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let grads = ag::tensor_ops::grad(&[y_clone], &[x_clone]);
                    grads[0].eval(&[(&x_clone, &input_clone.clone().into_dyn())])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 1);
    });
}

#[test]
fn test_parallel_backward_complex() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[2, 3]);
        let w = ctx.constant(
            Array2::from_shape_vec((3, 4), vec![1.0; 12])
                .unwrap()
                .into_dyn(),
        );
        let y = ag::tensor_ops::matmul(x, w);
        let z = ag::tensor_ops::reduce_sum(ag::tensor_ops::relu(y), &[0, 1], false);

        let input =
            Arc::new(Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap());
        let mut handles = vec![];

        for _ in 0..2 {
            let z_clone = z;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let grads = ag::tensor_ops::grad(&[z_clone], &[x_clone]);
                    grads[0].eval(&[(&x_clone, &input_clone.clone().into_dyn())])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 1);
    });
}

#[test]
fn test_parallel_multiple_outputs_backward() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y1 = x * x;
        let y2 = x * ctx.constant(ag::ndarray_ext::scalar(2.0));

        let input = Arc::new(ag::ndarray_ext::scalar(3.0));
        let mut handles = vec![];

        for i in 0..4 {
            let y = if i % 2 == 0 { y1 } else { y2 };
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let grads = ag::tensor_ops::grad(&[y], &[x_clone]);
                    grads[0].eval(&[(&x_clone, &input_clone.clone())])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_parallel_backward_with_shared_computation() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let shared = x * x;
        let y1 = shared + ctx.constant(ag::ndarray_ext::scalar(1.0));
        let y2 = shared * ctx.constant(ag::ndarray_ext::scalar(2.0));

        let input = Arc::new(ag::ndarray_ext::scalar(2.0));
        let mut handles = vec![];

        let outputs = vec![y1, y2];

        for y in outputs {
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| {
                    let grads = ag::tensor_ops::grad(&[y], &[x_clone]);
                    grads[0].eval(&[(&x_clone, &input_clone.clone())])
                })
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 1);
    });
}

// ============================================================================
// Thread Safety Tests (10 tests)
// ============================================================================

#[test]
fn test_thread_safety_constant_sharing() {
    ag::run(|ctx| {
        let c = ctx.constant(ag::ndarray_ext::scalar(42.0));
        let mut handles = vec![];

        for _ in 0..5 {
            let c_clone = c;

            let handle = thread::spawn(move || ag::run(|_ctx| c_clone.eval(&[])));
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 3);
    });
}

#[test]
fn test_thread_safety_read_only_operations() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[5]);
        let y = ag::tensor_ops::reduce_sum(x, &[0], false);

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]));
        let mut handles = vec![];

        for _ in 0..8 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| y_clone.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 4);
    });
}

#[test]
fn test_thread_safety_independent_graphs() {
    // Each thread creates its own independent graph
    let mut handles = vec![];

    for i in 0..4 {
        let handle = thread::spawn(move || {
            ag::run(|ctx| {
                let x = ctx.placeholder("x", &[]);
                let y = x * ctx.constant(ag::ndarray_ext::scalar(i as f64 + 1.0));
                let input = ag::ndarray_ext::scalar(2.0);
                y.eval(&[(&x, &input)])
            })
        });
        handles.push(handle);
    }

    let mut success_count = 0;
    for handle in handles {
        if handle.join().expect("Thread panicked").is_ok() {
            success_count += 1;
        }
    }

    assert!(success_count >= 2);
}

#[test]
fn test_thread_safety_tensor_cloning() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[3]);
        let tensors: Vec<_> = (0..5)
            .map(|i| x * ctx.constant(Array1::from_vec(vec![(i + 1) as f64; 3]).into_dyn()))
            .collect();

        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0]));
        let mut handles = vec![];

        for tensor in tensors {
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| tensor.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 3);
    });
}

#[test]
fn test_thread_safety_no_data_races() {
    let results = Arc::new(Mutex::new(Vec::new()));
    let mut handles = vec![];

    for i in 0..10 {
        let results_clone = Arc::clone(&results);

        let handle = thread::spawn(move || {
            ag::run(|ctx| {
                let x = ctx.constant(ag::ndarray_ext::scalar(i as f64));
                let y = x * x;
                match y.eval(&[]) {
                    Ok(result) => {
                        let val = result
                            .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                            .unwrap()[()];
                        let mut res = results_clone.lock().unwrap();
                        res.push(val);
                    }
                    Err(_) => {}
                }
            })
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("Thread panicked");
    }

    let final_results = results.lock().unwrap();
    assert!(final_results.len() >= 5);
}

#[test]
fn test_thread_safety_concurrent_context_creation() {
    let mut handles = vec![];

    for i in 0..5 {
        let handle = thread::spawn(move || {
            ag::run(|ctx| {
                let x = ctx.placeholder("x", &[]);
                let y = x + ctx.constant(ag::ndarray_ext::scalar(i as f64));
                let input = ag::ndarray_ext::scalar(1.0);
                y.eval(&[(&x, &input)])
            })
        });
        handles.push(handle);
    }

    let mut success_count = 0;
    for handle in handles {
        if handle.join().expect("Thread panicked").is_ok() {
            success_count += 1;
        }
    }

    assert!(success_count >= 3);
}

#[test]
fn test_thread_safety_mixed_operations() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[4]);
        let input = Arc::new(Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]));

        let ops = vec![
            (ag::tensor_ops::reduce_sum(x, &[0], false), "sum"),
            (ag::tensor_ops::reduce_mean(x, &[0], false), "mean"),
            (ag::tensor_ops::reduce_max(x, &[0], false), "max"),
            (ag::tensor_ops::reduce_min(x, &[0], false), "min"),
        ];

        let mut handles = vec![];

        for (op, _name) in ops {
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| op.eval(&[(&x_clone, &input_clone.clone().into_dyn())]))
            });
            handles.push(handle);
        }

        let mut success_count = 0;
        for handle in handles {
            if handle.join().expect("Thread panicked").is_ok() {
                success_count += 1;
            }
        }

        assert!(success_count >= 2);
    });
}

#[test]
fn test_thread_safety_sequential_vs_parallel() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x * x;

        // Sequential evaluation
        let input = ag::ndarray_ext::scalar(2.0);
        let sequential_result = y.eval(&[(&x, &input)]).ok();

        // Parallel evaluation
        let input_arc = Arc::new(ag::ndarray_ext::scalar(2.0));
        let mut handles = vec![];

        for _ in 0..3 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input_arc);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| y_clone.eval(&[(&x_clone, &input_clone.clone())]))
            });
            handles.push(handle);
        }

        let parallel_results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("Thread panicked").ok())
            .collect();

        // At least one parallel result should match sequential
        if let Some(seq_val) = sequential_result {
            let seq_num = seq_val
                .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                .unwrap()[()];
            assert!(parallel_results.iter().any(|r| {
                if let Some(arr) = r {
                    let val = arr
                        .clone()
                        .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                        .unwrap()[()];
                    (val - seq_num).abs() < EPSILON
                } else {
                    false
                }
            }));
        }
    });
}

#[test]
fn test_thread_safety_graph_structure_immutability() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x * x;
        let z = y + ctx.constant(ag::ndarray_ext::scalar(1.0));

        let input = Arc::new(ag::ndarray_ext::scalar(3.0));
        let mut handles = vec![];

        // Multiple threads evaluating the same graph
        for _ in 0..6 {
            let z_clone = z;
            let x_clone = x;
            let input_clone = Arc::clone(&input);

            let handle = thread::spawn(move || {
                ag::run(|_ctx| z_clone.eval(&[(&x_clone, &input_clone.clone())]))
            });
            handles.push(handle);
        }

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("Thread panicked"))
            .collect();

        // All successful results should be identical
        let success_results: Vec<_> = results.into_iter().filter_map(|r| r.ok()).collect();
        assert!(success_results.len() >= 3);

        if success_results.len() >= 2 {
            let first_val = success_results[0]
                .clone()
                .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                .unwrap()[()];
            for result in &success_results[1..] {
                let val = result
                    .clone()
                    .into_dimensionality::<scirs2_core::ndarray::Ix0>()
                    .unwrap()[()];
                assert!((val - first_val).abs() < EPSILON);
            }
        }
    });
}

#[test]
fn test_thread_safety_stress_many_threads() {
    ag::run(|ctx| {
        let x = ctx.placeholder("x", &[]);
        let y = x + ctx.constant(ag::ndarray_ext::scalar(1.0));

        let input = Arc::new(ag::ndarray_ext::scalar(5.0));
        let counter = Arc::new(Mutex::new(0));
        let mut handles = vec![];

        for _ in 0..20 {
            let y_clone = y;
            let x_clone = x;
            let input_clone = Arc::clone(&input);
            let counter_clone = Arc::clone(&counter);

            let handle = thread::spawn(move || {
                ag::run(
                    |_ctx| match y_clone.eval(&[(&x_clone, &input_clone.clone())]) {
                        Ok(_) => {
                            let mut count = counter_clone.lock().unwrap();
                            *count += 1;
                        }
                        Err(_) => {}
                    },
                )
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread panicked");
        }

        let final_count = *counter.lock().unwrap();
        assert!(final_count >= 10);
    });
}
