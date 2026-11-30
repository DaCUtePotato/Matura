// This file contains all the prerequisites and the model. It alone doesn't do anything
// and the model has to be created in main.rs and run/trained there too. This is just
// for all the framework and functions and stuff
use bincode::{Decode, Encode};
use rand::RngExt;
use rand::distr::Uniform;
use rand::rngs::ThreadRng;
use rayon::prelude::*;

use crate::{L2_LAMBDA, MOMENTUM_BETA, NUM_CLASSES};

pub fn sigmoid(vector: &[f32]) -> Vec<f32> {
    vector
        .iter()
        .map(|&s| {
            // assert!(
            //     !s.is_nan() && !s.is_infinite(),
            //     "Input to sigmoid is NaN/infinite"
            // );
            if s >= 0. {
                let result = (1.) / (1. + (-s).exp());
                // assert!(
                //     !result.is_nan() && !result.is_infinite(),
                //     "NaN/infinity found in Sigmoid"
                // );
                result
            } else {
                let result = (s.exp()) / (1. + s.exp());
                // assert!(
                //     !result.is_nan() && !result.is_infinite(),
                //     "NaN/infinity found in Sigmoid + negative"
                // );
                result
            }
        })
        .collect::<Vec<f32>>()
}

pub fn tanh(vector: &[f32]) -> Vec<f32> {
    vector
        .iter()
        .map(|s| {
            // assert!(
            //     !s.is_nan() && !s.is_infinite(),
            //     "Input to tanh was NaN/infinite"
            // );
            s.tanh()
        })
        .collect::<Vec<f32>>()
}

pub fn linear(input: &[f32], weights: &Matrix, biases: &[f32]) -> Vec<f32> {
    weights
        .data
        .chunks(weights.columns)
        .zip(biases.iter())
        .map(|(row_weights, bias)| {
            // assert!(
            //     !bias.is_nan() && !bias.is_infinite(),
            //     "NaN/infinite bias found in linear"
            // );
            row_weights
                .iter()
                .zip(input.iter())
                .map(|(w, i)| {
                    // assert!(
                    //     !w.is_nan() && !w.is_infinite(),
                    //     "Weight was NaN/infinite in linear"
                    // );
                    // assert!(
                    //     !i.is_nan() && !i.is_infinite(),
                    //     "Invalid input to linear function"
                    // );
                    // assert!(
                    //     !(w * i).is_nan() && !(w * i).is_infinite(),
                    //     "Weight with input product yields NaN in linear"
                    // );
                    w * i
                })
                .sum::<f32>()
                + bias
        })
        .collect()
}

pub fn do_attention(outputs: &Matrix, attention: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut a: Vec<f32> = vec![];

    for oo in outputs.rows() {
        a.push(scalar_product(oo, attention))
    }
    softmax(&mut a);
    let mut output: Vec<f32> = vec![0.; outputs.columns];
    for (i, oo) in outputs.rows().enumerate() {
        output = add(&output, &scalar(oo, &a[i]));
    }
    (output, a)
}

pub fn calculate_attention_grad(
    g: &[f32], // Loss from the Classification Head
    attention: &[f32],
    outputs: &Matrix,
    omega: &[f32], // Vector that gets fed to Classification Head
    alphae: &[f32],
) -> (Vec<f32>, Matrix) {
    let gomega = scalar_product(g, omega);
    let mut out_grad = Matrix::new(outputs.rows, outputs.columns);
    let mut attention_grad = vec![0.; attention.len()];
    for (o_i, output) in outputs.rows().enumerate() {
        let scalar = (scalar_product(g, output) - gomega) * alphae[o_i];
        for (o_r, outputt) in output.iter().enumerate() {
            out_grad.set(o_i, o_r, alphae[o_i] * g[o_r] + attention[o_r] * scalar);
            attention_grad[o_r] += outputt * scalar;
        }
    }
    (attention_grad, out_grad)
}

pub fn scalar(vector: &[f32], scalar: &f32) -> Vec<f32> {
    vector.iter().map(|s| s * scalar).collect()
}

pub fn apply_momentum(gradient: &Matrix, shadow_matrix: &mut Matrix) {
    shadow_matrix.data = scalar(&shadow_matrix.data, &MOMENTUM_BETA);
    shadow_matrix.madd(gradient);
}

pub fn max(a: &[f32]) -> f32 {
    a.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
}

pub fn min(a: &[f32]) -> f32 {
    a.iter().fold(f32::INFINITY, |a, &b| a.min(b))
}

pub fn multiply(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(a, b)| a * b).collect()
}

pub fn scalar_product(a: &[f32], b: &[f32]) -> f32 {
    let mut sum: f32 = 0.;
    for (i, aa) in a.iter().enumerate() {
        sum += aa * b[i];
    }
    sum
}

pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(a, b)| a + b).collect()
}

pub fn subs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(a, b)| a - b).collect()
}

pub fn average(v: &Matrix) -> Vec<f32> {
    let mut r: Vec<f32> = vec![0.; v.columns];
    for (i, rr) in r.iter_mut().enumerate() {
        for vv in v.rows() {
            *rr += vv[i]
        }
    }
    r = scalar(&r, &(1. / (v.rows as f32)));
    r
}

pub fn concatify(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut result: Vec<f32> = a.to_vec();
    result.extend_from_slice(b);
    result
}

pub fn softmax(vector: &mut [f32]) {
    let max = vector.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    for s in vector.iter_mut() {
        *s = (*s - max).exp()
    }
    let sum: f32 = vector.iter().sum();
    for s in vector.iter_mut() {
        *s /= sum
    }
}

pub fn xavier_value(rng: &mut ThreadRng, num_inputs: usize, num_outputs: usize) -> f32 {
    let range: f32 = f32::sqrt(6. / (num_inputs as f32 + num_outputs as f32));
    rng.sample(Uniform::new(-range, range).unwrap())
}

pub fn loss(output: &[f32], actual: &[f32]) -> f32 {
    let mut sum: f32 = 0.;
    for (i, _) in output.iter().enumerate() {
        sum += -actual[i] * (output[i] + 69e-15).ln();
    }
    sum
}

pub fn update_weights(weights: &mut Matrix, gradient: &Matrix, learning_rate: &f32) {
    for i in 0..weights.rows {
        for j in 0..weights.columns {
            weights.set(
                i,
                j,
                weights.get(i, j)
                    - (clip(&gradient.get(i, j)) + L2_LAMBDA * weights.get(i, j)) * learning_rate,
            )
        }
    }
}

pub fn update_weights_batched(
    weights: &mut Matrix,
    gradient: &Matrix,
    learning_rate: &f32,
    batch_size: &f32,
) {
    // Parallel weight updates
    weights
        .data
        .par_iter_mut()
        .zip(gradient.data.par_iter())
        .for_each(|(w, g)| *w -= (clip(&(g / batch_size)) + L2_LAMBDA * *w) * learning_rate);
}

pub fn clip(gradient: &f32) -> f32 {
    // assert!(
    //     !gradient.is_nan() && !gradient.is_infinite(),
    //     "NaN/infinity found in weights/biases updates."
    // );
    gradient.clamp(-1., 1.)
}

// extremely simple, single-layered NN because we only have single-layered ones in lstm :3
#[derive(Debug, PartialEq, Encode, Decode)]
pub struct NN {
    weights: Matrix,
    biases: Vec<f32>,
}

impl NN {
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        linear(input, &self.weights, &self.biases)
    }
    pub fn new(num_inputs: usize, num_outputs: usize) -> Self {
        let mut x = NN {
            weights: Matrix::new(num_outputs, num_inputs),
            biases: vec![],
        };
        let mut rng = rand::rng();
        for i in 0..x.weights.rows {
            for j in 0..x.weights.columns {
                x.weights
                    .set(i, j, xavier_value(&mut rng, num_inputs, num_outputs));
            }
            x.biases.push(0.)
        }
        x
    }
    pub fn initialize() -> Self {
        NN {
            weights: Matrix::initialize(),
            biases: vec![],
        }
    }
    pub fn clone(&self) -> Self {
        NN {
            weights: self.weights.clone(),
            biases: self.biases.clone(),
        }
    }
}

#[derive(Debug, PartialEq, Encode, Decode)]
pub struct Matrix {
    pub rows: usize,
    pub columns: usize,
    pub data: Vec<f32>,
}
impl Matrix {
    pub fn initialize() -> Self {
        Matrix {
            rows: 0,
            columns: 0,
            data: vec![],
        }
    }
    pub fn new(rows: usize, columns: usize) -> Self {
        Matrix {
            rows,
            columns,
            data: vec![0.; rows * columns],
        }
    }
    // pub fn get_row(&self, row: usize) -> &[f32] {
    //     &self.data[row * self.columns..row * self.columns + self.columns]
    // }
    pub fn get(&self, row: usize, column: usize) -> f32 {
        self.data[row * self.columns + column]
    }
    pub fn set(&mut self, row: usize, column: usize, value: f32) {
        self.data[row * self.columns + column] = value;
    }
    pub fn madd(&mut self, other: &Matrix) {
        self.data
            .iter_mut()
            .zip(other.data.iter())
            .for_each(|(x1, x2)| *x1 += x2);
    }

    pub fn add_outer_product(&mut self, a: &[f32], b: &[f32]) {
        for (row, &ai) in self.data.chunks_mut(self.columns).zip(a) {
            for (w, &bj) in row.iter_mut().zip(b) {
                *w += ai * bj;
            }
        }
    }

    pub fn transmult_head(&self, vector: &[f32], n: usize) -> Vec<f32> {
        let mut result = vec![0.; n];
        for (row, &v) in vector.iter().enumerate() {
            let r = &self.data[row * self.columns..row * self.columns + n];
            for (val, weight) in result.iter_mut().zip(r) {
                *val += weight * v;
            }
        }
        result
    }
    pub fn clone(&self) -> Self {
        Matrix {
            rows: self.rows,
            columns: self.columns,
            data: self.data.clone(),
        }
    }
    pub fn rows(&self) -> std::slice::Chunks<'_, f32> {
        self.data.chunks(self.columns)
    }
    pub fn append(&mut self, vector: &[f32]) {
        if self.rows > 0 {
            assert_eq!(
                vector.len(),
                self.columns,
                "Vector length ({}) does not match the column count of the matrix ({})",
                vector.len(),
                self.columns
            );
        } else {
            self.columns = vector.len();
        }
        self.rows += 1;
        self.data.extend_from_slice(vector);
    }

    pub fn mask(&mut self, max_t: usize, max_f: usize) {
        let mut rng = rand::rng();
        let end = rng.random_range(0..=max_t.min(self.rows));
        let start = rng.random_range(0..=self.rows - end);

        for row in start..start + end {
            for column in 0..self.columns {
                self.set(row, column, 0.);
            }
        }

        let end = rng.random_range(0..=max_f.min(self.columns));
        let start = rng.random_range(0..=self.columns - end);

        for row in 0..self.rows {
            for column in start..start + end {
                self.set(row, column, 0.);
            }
        }
    }
}

#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, PartialEq, Encode, Decode)]

pub struct LSTM {
    // Forget gate
    s1: NN,
    // Input gate (new memory!!)
    s2: NN,
    // Cell/Candidate gate
    t: NN,
    // Output gate
    s3: NN,
    // Attention vector
    v: Vec<f32>,
}

impl LSTM {
    pub fn forward_pass(
        &self,
        memory_lane: &[f32],
        main_lane: &[f32],
        input: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let concatified = concatify(main_lane, input);
        let memory_lane = add(
            &multiply(&sigmoid(&self.s1.forward(&concatified)), memory_lane),
            &multiply(
                &sigmoid(&self.s2.forward(&concatified)),
                &tanh(&self.t.forward(&concatified)),
            ),
        );
        let output = multiply(
            &tanh(&memory_lane),
            &sigmoid(&self.s3.forward(&concatified)),
        );
        (output, memory_lane)
    }
    pub fn new(num_inputs: usize, memory_lane_size: usize) -> Self {
        let mut s1 = NN::new(num_inputs + memory_lane_size, memory_lane_size);
        s1.biases.fill(1.);

        LSTM {
            s1,
            s2: NN::new(num_inputs + memory_lane_size, memory_lane_size),
            t: NN::new(num_inputs + memory_lane_size, memory_lane_size),
            s3: NN::new(num_inputs + memory_lane_size, memory_lane_size),
            v: vec![0.; memory_lane_size],
        }
    }
    pub fn initialize() -> Self {
        LSTM {
            s1: NN::initialize(),
            s2: NN::initialize(),
            t: NN::initialize(),
            s3: NN::initialize(),
            v: vec![],
        }
    }
    pub fn clone(&self) -> Self {
        LSTM {
            s1: self.s1.clone(),
            s2: self.s2.clone(),
            t: self.t.clone(),
            s3: self.s3.clone(),
            v: self.v.clone(),
        }
    }
    pub fn training_forward_pass(
        &self,
        memory_lane: &[f32],
        main_lane: &[f32],
        input: &[f32],
    ) -> LSTMHiddenState {
        let concatified = concatify(main_lane, input);
        let s1 = sigmoid(&self.s1.forward(&concatified));
        let s2 = sigmoid(&self.s2.forward(&concatified));
        let s3 = sigmoid(&self.s3.forward(&concatified));
        let t = self.t.forward(&concatified);
        let memory_lane = add(&multiply(&s1, memory_lane), &multiply(&s2, &tanh(&t)));
        let output = multiply(&tanh(&memory_lane), &s3);

        LSTMHiddenState {
            concatified,
            memory_lane: memory_lane.clone(),
            main_lane: output.clone(),
            s1,
            s2,
            t,
            s3,
        }
    }

    // Back-propagation through time :)
    pub fn gitgud(
        &mut self,
        a_t: &[f32],
        saved_hidden_states: &[LSTMHiddenState],
        learning_rate: &f32,
    ) {
        let concatified_size = saved_hidden_states[0].concatified.len();
        let gate_size = saved_hidden_states[0].main_lane.len();

        let mut sum_s1: Matrix = Matrix::new(gate_size, concatified_size);
        let mut sum_s2: Matrix = sum_s1.clone();
        let mut sum_s3: Matrix = sum_s1.clone();
        let mut sum_t: Matrix = sum_s1.clone();

        let mut bias_grad_s1 = vec![0.; gate_size];
        let mut bias_grad_s2 = bias_grad_s1.clone();
        let mut bias_grad_s3 = bias_grad_s1.clone();
        let mut bias_grad_t = bias_grad_s1.clone();

        let mut dc_next = vec![0.; gate_size];
        let mut a_t = a_t.to_vec();

        for (i, state) in saved_hidden_states.iter().rev().enumerate() {
            let c_prev = if i + 1 < saved_hidden_states.len() {
                saved_hidden_states[saved_hidden_states.len() - i - 2]
                    .memory_lane
                    .clone()
            } else {
                vec![0.; state.memory_lane.len()]
            };
            let c_now = multiply(
                &a_t,
                &multiply(
                    &state.s3,
                    &tanh(&state.memory_lane)
                        .iter()
                        .map(|s| 1. - s * s)
                        .collect::<Vec<f32>>(),
                ),
            );
            let c = add(&dc_next, &c_now);

            let dc_bob: Vec<f32> = multiply(&c, &state.s2);
            let c_bob: Vec<f32> = tanh(&state.t);
            let t: Vec<f32> = multiply(
                &dc_bob,
                &(tanh(&state.t)
                    .iter()
                    .map(|s| 1. - s * s)
                    .collect::<Vec<f32>>()),
            );
            let s1 = multiply(
                &c,
                &multiply(
                    &c_prev,
                    &multiply(
                        &state.s1,
                        &state.s1.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
            );
            let s2 = multiply(
                &c,
                &multiply(
                    &c_bob,
                    &multiply(
                        &state.s2,
                        &state.s2.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
            );
            let s3 = multiply(
                &multiply(
                    &a_t,
                    &multiply(
                        &state.s3,
                        &state.s3.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
                &tanh(&state.memory_lane),
            );
            sum_s1.add_outer_product(&s1, &state.concatified);
            sum_s2.add_outer_product(&s2, &state.concatified);
            sum_s3.add_outer_product(&s3, &state.concatified);
            sum_t.add_outer_product(&t, &state.concatified);

            bias_grad_s1 = add(&bias_grad_s1, &s1);
            bias_grad_s2 = add(&bias_grad_s2, &s2);
            bias_grad_s3 = add(&bias_grad_s3, &s3);
            bias_grad_t = add(&bias_grad_t, &t);

            dc_next = multiply(&c, &state.s1)
                .iter()
                .map(|s| s.clamp(-0.5, 0.5))
                .collect();

            let n = state.main_lane.len();

            a_t = add(
                &add(
                    &self.s1.weights.transmult_head(&s1, n),
                    &self.s2.weights.transmult_head(&s2, n),
                ),
                &add(
                    &self.s3.weights.transmult_head(&s3, n),
                    &self.t.weights.transmult_head(&t, n),
                ),
            )
            .to_vec()
            .iter()
            .map(|s| s.clamp(-0.5, 0.5))
            .collect();
        }
        update_weights(&mut self.s1.weights, &sum_s1, learning_rate);
        update_weights(&mut self.s2.weights, &sum_s2, learning_rate);
        update_weights(&mut self.s3.weights, &sum_s3, learning_rate);
        update_weights(&mut self.t.weights, &sum_t, learning_rate);
        self.s1.biases = add(
            &self.s1.biases,
            &bias_grad_s1
                .iter()
                .map(|s| -clip(s) * learning_rate)
                .collect::<Vec<f32>>(),
        );
        self.s2.biases = add(
            &self.s2.biases,
            &bias_grad_s2
                .iter()
                .map(|s| -clip(s) * learning_rate)
                .collect::<Vec<f32>>(),
        );
        self.s3.biases = add(
            &self.s3.biases,
            &bias_grad_s3
                .iter()
                .map(|s| -clip(s) * learning_rate)
                .collect::<Vec<f32>>(),
        );
        self.t.biases = add(
            &self.t.biases,
            &bias_grad_t
                .iter()
                .map(|s| -clip(s) * learning_rate)
                .collect::<Vec<f32>>(),
        );
    }
    pub fn calculate_changes_sum(
        &self,
        grads: &Matrix,
        saved_hidden_states: &[LSTMHiddenState],
    ) -> SumChanges {
        let concatified_size = saved_hidden_states[0].concatified.len();
        let gate_size = saved_hidden_states[0].main_lane.len();

        let mut sum_s1: Matrix = Matrix::new(gate_size, concatified_size);
        let mut sum_s2: Matrix = sum_s1.clone();
        let mut sum_s3: Matrix = sum_s1.clone();
        let mut sum_t: Matrix = sum_s1.clone();

        let mut bias_grad_s1 = vec![0.; gate_size];
        let mut bias_grad_s2 = bias_grad_s1.clone();
        let mut bias_grad_s3 = bias_grad_s1.clone();
        let mut bias_grad_t = bias_grad_s1.clone();

        assert_eq!(
            grads.rows,
            saved_hidden_states.len(),
            "GRAD ROWS != TIME STEPS"
        );

        let mut dc_next = vec![0.; gate_size];
        let rev = grads.rows().rev().collect::<Vec<&[f32]>>();
        let mut a_t = rev[0].to_vec(); // Reverse because attention goes from front to back and bptt from back to front
        for (i, state) in saved_hidden_states.iter().rev().enumerate() {
            let c_prev = if i + 1 < saved_hidden_states.len() {
                saved_hidden_states[saved_hidden_states.len() - i - 2]
                    .memory_lane
                    .clone()
            } else {
                vec![0.; state.memory_lane.len()]
            };
            let c_now = multiply(
                &a_t,
                &multiply(
                    &state.s3,
                    &tanh(&state.memory_lane)
                        .iter()
                        .map(|s| 1. - s * s)
                        .collect::<Vec<f32>>(),
                ),
            );
            let c = add(&dc_next, &c_now);

            let dc_bob: Vec<f32> = multiply(&c, &state.s2);
            let c_bob: Vec<f32> = tanh(&state.t);
            let t: Vec<f32> = multiply(
                &dc_bob,
                &(tanh(&state.t)
                    .iter()
                    .map(|s| 1. - s * s)
                    .collect::<Vec<f32>>()),
            );
            let s1 = multiply(
                &c,
                &multiply(
                    &c_prev,
                    &multiply(
                        &state.s1,
                        &state.s1.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
            );
            let s2 = multiply(
                &c,
                &multiply(
                    &c_bob,
                    &multiply(
                        &state.s2,
                        &state.s2.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
            );
            let s3 = multiply(
                &multiply(
                    &a_t,
                    &multiply(
                        &state.s3,
                        &state.s3.iter().map(|s| 1. - s).collect::<Vec<f32>>(),
                    ),
                ),
                &tanh(&state.memory_lane),
            );
            sum_s1.add_outer_product(&s1, &state.concatified);
            sum_s2.add_outer_product(&s2, &state.concatified);
            sum_s3.add_outer_product(&s3, &state.concatified);
            sum_t.add_outer_product(&t, &state.concatified);

            bias_grad_s1 = add(&bias_grad_s1, &s1);
            bias_grad_s2 = add(&bias_grad_s2, &s2);
            bias_grad_s3 = add(&bias_grad_s3, &s3);
            bias_grad_t = add(&bias_grad_t, &t);

            dc_next = multiply(&c, &state.s1)
                .iter()
                .map(|s| s.clamp(-5., 5.))
                .collect();

            let n = state.main_lane.len();

            if i + 1 < saved_hidden_states.len() {
                a_t = add(
                    &add(
                        &add(
                            &self.s1.weights.transmult_head(&s1, n),
                            &self.s2.weights.transmult_head(&s2, n),
                        ),
                        &add(
                            &self.s3.weights.transmult_head(&s3, n),
                            &self.t.weights.transmult_head(&t, n),
                        ),
                    ),
                    rev[i + 1],
                )
                .to_vec()
                .iter()
                .map(|s| s.clamp(-0.5, 0.5))
                .collect();
            }
        }
        SumChanges {
            sum_s1,
            sum_s2,
            sum_t,
            sum_s3,
            bias_grad_s1,
            bias_grad_s2,
            bias_grad_t,
            bias_grad_s3,
        }
    }
    fn change_weights_batched(
        &mut self,
        sum_changes: SumChanges,
        learning_rate: &f32,
        batch_size: &i64,
    ) {
        let batch_size = *batch_size as f32;

        let sum_s1 = sum_changes.sum_s1;
        let sum_s2 = sum_changes.sum_s2;
        let sum_s3 = sum_changes.sum_s3;
        let sum_t = sum_changes.sum_t;

        update_weights_batched(&mut self.s1.weights, &sum_s1, learning_rate, &batch_size);
        update_weights_batched(&mut self.s2.weights, &sum_s2, learning_rate, &batch_size);
        update_weights_batched(&mut self.s3.weights, &sum_s3, learning_rate, &batch_size);
        update_weights_batched(&mut self.t.weights, &sum_t, learning_rate, &batch_size);

        let bias_grad_s1 = sum_changes.bias_grad_s1;
        let bias_grad_s2 = sum_changes.bias_grad_s2;
        let bias_grad_s3 = sum_changes.bias_grad_s3;
        let bias_grad_t = sum_changes.bias_grad_t;

        self.s1.biases = add(
            &self.s1.biases,
            &bias_grad_s1
                .iter()
                .map(|s| -clip(s) * learning_rate / batch_size)
                .collect::<Vec<f32>>(),
        );
        self.s2.biases = add(
            &self.s2.biases,
            &bias_grad_s2
                .iter()
                .map(|s| -clip(s) * learning_rate / batch_size)
                .collect::<Vec<f32>>(),
        );
        self.s3.biases = add(
            &self.s3.biases,
            &bias_grad_s3
                .iter()
                .map(|s| -clip(s) * learning_rate / batch_size)
                .collect::<Vec<f32>>(),
        );
        self.t.biases = add(
            &self.t.biases,
            &bias_grad_t
                .iter()
                .map(|s| -clip(s) * learning_rate / batch_size)
                .collect::<Vec<f32>>(),
        );
    }
}
#[derive(Debug, PartialEq, Encode, Decode)]

pub struct ClassificationHead {
    n: NN,
}

impl ClassificationHead {
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        // println!("Rows: {:?}", &self.n.weights.rows);
        // println!("Columns: {:?}", &self.n.weights.columns);
        // println!("input size: {:?}", input.len());
        // println!("output size: {:?}", self.n.forward(input).len());

        let mut fw = self.n.forward(input);
        softmax(&mut fw);
        fw
    }
    pub fn new(num_memory_lane: usize, num_classes: usize) -> Self {
        ClassificationHead {
            n: NN::new(num_memory_lane, num_classes),
        }
    }
    pub fn initialize() -> Self {
        ClassificationHead {
            n: NN::initialize(),
        }
    }
    pub fn clone(&self) -> Self {
        ClassificationHead { n: self.n.clone() }
    }
    // Backprop for the ClassificationHead
    pub fn gitgud(
        &mut self,
        learning_rate: &f32,
        actual: &[f32],
        output: &[f32],
        input: &[f32],
    ) -> Vec<f32> {
        // println!("Rows: {:?}", self.n.weights.rows);
        // println!("Columns: {:?}", self.n.weights.columns);
        // println!("Input len: {:?}", input.len());
        // println!("Output len: {:?}", output.len());

        let mut new_loss: Vec<f32> = vec![];

        let classes = output.len(); // or actual.len()
        for j in 0..input.len() {
            let mut sum = 0.;
            for i in 0..classes {
                sum += (output[i] - actual[i]) * self.n.weights.get(i, j);
            }
            new_loss.push(sum);
        }
        for i in 0..self.n.weights.rows {
            for (k, val) in input.iter().enumerate() {
                // Review and understand exactly what the hell is going on with this goofy aah
                // gradient
                self.n.weights.set(
                    i,
                    k,
                    self.n.weights.get(i, k) - learning_rate * (output[i] - actual[i]) * val,
                );
            }
            self.n.biases[i] -= learning_rate * (output[i] - actual[i]);
        }
        new_loss
    }
    fn calculate_change(
        &self,
        actual: &[f32],
        output: &[f32],
        input: &[f32],
        learning_rate: &f32,
        batch_size: &i64,
    ) -> (Vec<f32>, Matrix, Vec<f32>) {
        let mut new_loss: Vec<f32> = vec![];

        let batch_size = *batch_size as f32;

        for j in 0..input.len() {
            let mut sum = 0.;
            for i in 0..NUM_CLASSES {
                sum += (output[i] - actual[i]) * self.n.weights.get(i, j);
            }
            new_loss.push(sum);
        }
        let mut change_weights: Matrix = Matrix::new(self.n.weights.rows, self.n.weights.columns);
        let mut change_bias: Vec<f32> = vec![];

        for i in 0..self.n.weights.rows {
            for (k, val) in input.iter().enumerate() {
                // Review and understand exactly what the hell is going on with this goofy aah
                // gradient
                change_weights.set(
                    i,
                    k,
                    -learning_rate * (output[i] - actual[i]) * val / batch_size,
                );
            }
            change_bias.push(-learning_rate * (output[i] - actual[i]) / batch_size);
        }

        (change_bias, change_weights, new_loss)
    }
    fn apply_changes(&mut self, change_bias: Vec<f32>, change_weights: Matrix) {
        self.n.weights.madd(&change_weights);
        self.n.biases = add(&self.n.biases, &change_bias);
    }
}

pub struct SumChanges {
    sum_s1: Matrix,
    sum_s2: Matrix,
    sum_t: Matrix,
    sum_s3: Matrix,
    bias_grad_s1: Vec<f32>,
    bias_grad_s2: Vec<f32>,
    bias_grad_t: Vec<f32>,
    bias_grad_s3: Vec<f32>,
}

impl SumChanges {
    fn add(&mut self, x: &SumChanges) {
        self.sum_s1.madd(&x.sum_s1);
        self.sum_s2.madd(&x.sum_s2);
        self.sum_s3.madd(&x.sum_s3);
        self.sum_t.madd(&x.sum_t);

        self.bias_grad_s1 = add(&self.bias_grad_s1, &x.bias_grad_s1);
        self.bias_grad_s2 = add(&self.bias_grad_s2, &x.bias_grad_s2);
        self.bias_grad_s3 = add(&self.bias_grad_s3, &x.bias_grad_s3);
        self.bias_grad_t = add(&self.bias_grad_t, &x.bias_grad_t);
    }
}

// Saved state of the lstm (main lane, input...)
#[derive(Debug, PartialEq, Encode, Decode)]

pub struct LSTMHiddenState {
    concatified: Vec<f32>,
    memory_lane: Vec<f32>,
    main_lane: Vec<f32>,
    s1: Vec<f32>, // The output of the Sigmoid 1
    s2: Vec<f32>, // Same here but for Sigmoid 2
    t: Vec<f32>, // DIFFERENT!! Here, the input is saved, not the output (the vector before tanh) :o
    s3: Vec<f32>, // You'll never guess...
}

#[derive(Debug, PartialEq, Encode, Decode)]

pub struct Model {
    pub memory_lane_size: usize,
    classification_head: ClassificationHead,
    lstm: LSTM,
}

impl Model {
    pub fn new(frame_size: usize, memory_lane_size: usize, num_classes: usize) -> Self {
        Model {
            memory_lane_size,
            classification_head: ClassificationHead::new(memory_lane_size, num_classes),
            lstm: LSTM::new(frame_size, memory_lane_size),
        }
    }
    pub fn initialize() -> Self {
        Model {
            memory_lane_size: 0,
            classification_head: ClassificationHead::initialize(),
            lstm: LSTM::initialize(),
        }
    }
    pub fn clone(&self) -> Self {
        Model {
            memory_lane_size: self.memory_lane_size,
            classification_head: self.classification_head.clone(),
            lstm: self.lstm.clone(),
        }
    }
    // This is a normal run
    pub fn forward(&self, frames: &Matrix) -> Vec<f32> {
        let mut memory_lane: Vec<f32> = vec![0.; self.memory_lane_size];
        let mut main_lane: Vec<f32> = vec![0.; self.memory_lane_size];
        let mut outputs: Matrix = Matrix::initialize();
        for frame in frames.rows() {
            (main_lane, memory_lane) =
                LSTM::forward_pass(&self.lstm, &memory_lane, &main_lane, frame);
            outputs.append(&main_lane)
        }
        ClassificationHead::forward(
            &self.classification_head,
            &do_attention(&outputs, &self.lstm.v).0,
        )
    }
    // This is where u pull all the stuff u need to backprop
    pub fn train_forward(&self, frames: &Matrix) -> (Vec<LSTMHiddenState>, Vec<f32>) {
        let mut memory_lane: Vec<f32> = vec![0.; self.memory_lane_size];
        let mut main_lane: Vec<f32> = vec![0.; self.memory_lane_size];
        let mut hidden_states: Vec<LSTMHiddenState> = vec![];
        let mut outputs: Matrix = Matrix::initialize();
        for frame in frames.rows() {
            let state = LSTM::training_forward_pass(&self.lstm, &memory_lane, &main_lane, frame);
            memory_lane = state.memory_lane.clone();
            main_lane = state.main_lane.clone();
            outputs.append(&main_lane);
            hidden_states.push(state);
        }
        let output = ClassificationHead::forward(
            &self.classification_head,
            &do_attention(&outputs, &self.lstm.v).0,
        );
        (hidden_states, output)
    }
    // This is where u call the backprops
    pub fn gitgud(
        &mut self,
        learning_rate: &f32,
        output: &[f32],
        actual: &[f32],
        saved_hidden_states: &[LSTMHiddenState],
    ) -> f32 {
        let mut mean: Matrix = Matrix::initialize();
        for s in saved_hidden_states {
            mean.append(&s.main_lane)
        }
        let input = average(&mean);
        let first_loss = ClassificationHead::gitgud(
            &mut self.classification_head,
            learning_rate,
            actual,
            output,
            &input,
        );
        LSTM::gitgud(
            &mut self.lstm,
            &first_loss,
            saved_hidden_states,
            learning_rate,
        );
        loss(output, actual)
    }

    pub fn gitgud_batched(
        &mut self,
        learning_rate: &f32,
        output: &[Vec<f32>],
        actual: &[Vec<f32>],
        all_saved_hidden_states: &[Vec<LSTMHiddenState>],
        shadow_gradients: &mut [Matrix; 4],
    ) -> f32 {
        let batch_size = all_saved_hidden_states.len();

        let mut result = (0..batch_size)
            .into_par_iter()
            .map(|i| {
                let sample = &all_saved_hidden_states[i];
                let sample_actual = &actual[i];
                let sample_output = &output[i];
                let mut inputs: Matrix = Matrix::initialize();
                for s in sample {
                    inputs.append(&s.main_lane);
                }
                let (omega, alphae) = do_attention(&inputs, &self.lstm.v);

                let (change_bias, change_weights, first_loss) =
                    ClassificationHead::calculate_change(
                        &self.classification_head,
                        sample_actual,
                        sample_output,
                        &omega,
                        learning_rate,
                        &(batch_size as i64),
                    );

                let (grad_attention, grad_outputs) =
                    calculate_attention_grad(&first_loss, &self.lstm.v, &inputs, &omega, &alphae);

                let lstm_changes = LSTM::calculate_changes_sum(&self.lstm, &grad_outputs, sample);

                let sample_loss = loss(sample_output, sample_actual);
                (
                    change_weights,
                    change_bias,
                    lstm_changes,
                    sample_loss,
                    grad_attention,
                )
            })
            .reduce_with(|mut acc, item| {
                acc.0.madd(&item.0);
                acc.1 = add(&acc.1, &item.1);
                acc.2.add(&item.2);
                acc.3 += item.3;
                acc.4 = add(&acc.4, &item.4);
                acc
            })
            .unwrap();

        ClassificationHead::apply_changes(&mut self.classification_head, result.1, result.0);

        self.lstm.v = subs(
            &self.lstm.v,
            &result
                .4
                .iter()
                .map(|s| learning_rate * clip(&(s / (batch_size as f32))))
                .collect::<Vec<f32>>(),
        );

        apply_momentum(&result.2.sum_s1, &mut shadow_gradients[0]);
        apply_momentum(&result.2.sum_s2, &mut shadow_gradients[1]);
        apply_momentum(&result.2.sum_s3, &mut shadow_gradients[2]);
        apply_momentum(&result.2.sum_t, &mut shadow_gradients[3]);

        result
            .2
            .sum_s1
            .data
            .copy_from_slice(&shadow_gradients[0].data);
        result
            .2
            .sum_s2
            .data
            .copy_from_slice(&shadow_gradients[1].data);
        result
            .2
            .sum_s3
            .data
            .copy_from_slice(&shadow_gradients[2].data);
        result
            .2
            .sum_t
            .data
            .copy_from_slice(&shadow_gradients[3].data);

        LSTM::change_weights_batched(
            &mut self.lstm,
            result.2,
            learning_rate,
            &(batch_size as i64),
        );
        result.3 / (batch_size as f32)
    }
}
