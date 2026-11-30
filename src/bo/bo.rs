use crate::*;
use bincode::{Decode, Encode};

use statrs::distribution::{Continuous, ContinuousCDF, Normal};

#[derive(Debug, PartialEq, Encode, Decode)]
pub struct GP {
    pub data: Vec<(Vec<f32>, f32)>,
    sigma: f64,
    alpha: f64,
    l: f64,
    noise: f64,
    y_mean: f64,
    y_std: f64,
    covariance: Matrixf64,
    weights: Vec<f64>,
}

impl GP {
    pub fn new(sigma: f64, alpha: f64, l: f64) -> Self {
        GP {
            data: vec![],
            sigma,
            alpha,
            l,
            noise: 1e-2,
            y_mean: 0.,
            y_std: 1.,
            covariance: Matrixf64::initialize(),
            weights: vec![],
        }
    }
    pub fn mean_variance(&self, hypers: &[f32]) -> (f64, f64) {
        let mut similarity: Vec<f64> = vec![];
        for (hype, _) in &self.data {
            similarity.push(self.rational_quadratic(hype, hypers))
        }

        let k = self.rational_quadratic(hypers, hypers);

        let v = self
            .covariance
            .forward_substitution(&similarity)
            .iter()
            .map(|s| s.powf(2.))
            .sum::<f64>();

        let variance = (k - v).max(0.);

        let mean: f64 = similarity
            .iter()
            .zip(&self.weights)
            .map(|(a, b)| a * b)
            .sum();
        (mean, variance)
    }
    pub fn rational_quadratic(&self, x1: &[f32], x2: &[f32]) -> f64 {
        let diff = subs(x1, x2);
        let squared_distance = diff.iter().map(|x| x.powf(2.) as f64).sum::<f64>();
        self.sigma.powf(2.)
            * (1. + squared_distance / (2. * self.alpha * self.l.powf(2.))).powf(-self.alpha)
    }
    pub fn norm_y(&self) -> Vec<f64> {
        self.data
            .iter()
            .map(|(_, y)| (*y as f64 - self.y_mean) / self.y_std)
            .collect()
    }
    pub fn best_standardized(&self) -> f64 {
        self.norm_y().into_iter().fold(f64::NEG_INFINITY, f64::max)
    }
    pub fn build_kernel(&mut self) {
        let n = self.data.len() as f64;
        self.y_mean = self.data.iter().map(|(_, y)| *y as f64).sum::<f64>() / n;
        let var = self
            .data
            .iter()
            .map(|(_, y)| (*y as f64 - self.y_mean).powi(2))
            .sum::<f64>()
            / n;
        let std = var.sqrt();
        self.y_std = if std > 1e-8 { std } else { 1. };

        let mut output: Matrixf64 = Matrixf64::new(self.data.len(), self.data.len());
        for (i, (hyper, _)) in self.data.iter().enumerate() {
            for (j, (hyper2, _)) in self.data.iter().enumerate() {
                output.set(i, j, self.rational_quadratic(hyper, hyper2));
                if i == j {
                    output.set(i, j, output.get(i, j) + self.noise);
                }
            }
        }
        self.covariance = output.cholesky();
        self.weights = self.calculate_weights();
    }
    pub fn calculate_weights(&self) -> Vec<f64> {
        let z = self.covariance.forward_substitution(&self.norm_y());
        self.covariance.transpose().backward_substitution(&z)
    }
}

fn expected_improvement(best: f64, mean: f64, variance: f64) -> f64 {
    let std = variance.sqrt();
    if std <= 0. {
        return 0.;
    }
    let z = (mean - best) / std;
    let n = Normal::standard();
    (mean - best) * n.cdf(z) + std * n.pdf(z) // Maximizing: (mean-best); minimizing: (best-mean)
}

fn acquire_hyper(ranges: &Ranges, samples: usize, gp: &GP) -> Vec<f32> {
    let mut best_u: Vec<f32> = ranges.random_sample();
    let mut best_ei = f64::NEG_INFINITY;
    let y_best = gp.best_standardized();
    for _ in 0..samples {
        let u = ranges.random_sample();
        let (mean, variance) = gp.mean_variance(&u);
        let improvement = expected_improvement(y_best, mean, variance);
        if improvement > best_ei {
            best_ei = improvement;
            best_u = u;
        }
    }
    best_u
}

pub fn optimize(
    ranges: &Ranges,
    trials: usize,
    samples: usize,
    start: usize,
    sigma: f64,
    alpha: f64,
    l: f64,
) {
    let mut gp = GP::new(sigma, alpha, l);
    let (mut training_set, validation_set) = load_sets();

    for t in 0..(trials + start) {
        // Get random samples from the sample space
        let u = if t < start {
            ranges.random_sample()
        } else {
            acquire_hyper(ranges, samples, &gp)
        };
        let hypers = ranges.decode(&u);
        println!(
            "Trial {t}: lr {:.1e}, lane {}, dec {:.3}",
            hypers.lr, hypers.lane, hypers.dec_const
        );

        // Create model
        let model = Model::new(N_BINS, hypers.lane, NUM_CLASSES);

        // Train and get accuracy
        let acc = do_training(
            model,
            (&mut training_set, &validation_set),
            VALIDATION_SET_PATH, // Calculate acc on val set because otherwise it would inflate test acc
            hypers.lr,
            hypers.dec_const,
            false,
            false,
        );

        gp.data.push((u, acc));
        gp.build_kernel();
        save_gp(&gp, GP_FILE_PATH);
    }
}

#[derive(Debug, PartialEq, Encode, Decode)]
pub struct Matrixf64 {
    rows: usize,
    columns: usize,
    data: Vec<f64>,
}

impl Matrixf64 {
    pub fn initialize() -> Self {
        Matrixf64 {
            rows: 0,
            columns: 0,
            data: vec![],
        }
    }
    pub fn new(rows: usize, columns: usize) -> Self {
        Matrixf64 {
            rows,
            columns,
            data: vec![0.; rows * columns],
        }
    }
    pub fn cholesky(&self) -> Self {
        let mut l = self.clone();
        for c in 0..self.columns {
            for r in 0..self.rows {
                // Set upper triangle to zero
                if r < c {
                    l.set(r, c, 0.);
                } else {
                    // Diagonal case
                    if c == r {
                        l.set(
                            r,
                            c,
                            f64::sqrt(
                                self.get(r, c)
                                    - if c != 0 {
                                        (0..c).map(|cc| l.get(r, cc).powf(2.)).sum::<f64>()
                                    } else {
                                        0.
                                    },
                            ),
                        )
                    }
                    // Non-diagonal case
                    else {
                        l.set(
                            r,
                            c,
                            1. / l.get(c, c)
                                * (self.get(r, c)
                                    - (0..c).map(|cc| l.get(r, cc) * l.get(c, cc)).sum::<f64>()),
                        )
                    }
                }
            }
        }
        l
    }
    pub fn forward_substitution(&self, v: &[f64]) -> Vec<f64> {
        let mut output: Vec<f64> = vec![0.; self.rows];
        for (i, value) in v.iter().enumerate() {
            let sum = (0..i).map(|j| self.get(i, j) * output[j]).sum::<f64>();
            output[i] = (value - sum) / self.get(i, i);
        }
        output
    }
    pub fn backward_substitution(&self, z: &[f64]) -> Vec<f64> {
        let mut output: Vec<f64> = vec![0.; self.rows];
        for i in (0..self.rows).rev() {
            let sum = (i + 1..self.rows)
                .map(|j| self.get(i, j) * output[j])
                .sum::<f64>();
            output[i] = (z[i] - sum) / self.get(i, i);
        }
        output
    }
    pub fn set(&mut self, row: usize, column: usize, value: f64) {
        self.data[row * self.columns + column] = value;
    }
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.data[row * self.columns + column]
    }

    pub fn clone(&self) -> Self {
        Matrixf64 {
            rows: self.rows,
            columns: self.columns,
            data: self.data.clone(),
        }
    }
    pub fn transpose(&self) -> Self {
        Matrixf64 {
            rows: self.columns,
            columns: self.rows,
            data: (0..self.columns)
                .flat_map(|c| {
                    (0..self.rows)
                        .map(move |r| self.data[r * self.columns + c])
                        .clone()
                })
                .collect(),
        }
    }
}

pub fn save_gp(gp: &GP, path: &str) {
    let bytes = bincode::encode_to_vec(gp, config::standard()).expect("Failed to encode GP");
    fs::write(path, bytes).expect("Failed to write file");
}

pub fn read_gp(path: &str) -> GP {
    let bytes = fs::read(path).expect("Failed to read file");
    let (gp, _): (GP, usize) =
        bincode::decode_from_slice(&bytes, config::standard()).expect("Failed to decode");
    gp
}

pub struct Hyper {
    pub lr: f32,
    pub lane: usize,
    pub dec_const: f32,
}

pub struct Ranges {
    pub lr_range: (f32, f32),
    pub lane_range: Vec<usize>,
    pub dec_range: (f32, f32),
}

impl Ranges {
    pub fn random_sample(&self) -> Vec<f32> {
        let mut rng = rand::rng();

        let idx = rng.random_range(0..self.lane_range.len());
        let lane = idx as f32 / (self.lane_range.len() - 1) as f32;

        vec![rng.random::<f32>(), lane, rng.random::<f32>()]
    }

    pub fn decode(&self, v: &[f32]) -> Hyper {
        let exp = self.lr_range.0 + v[0] * (self.lr_range.1 - self.lr_range.0);
        let idx = (v[1] * (self.lane_range.len() - 1) as f32).round() as usize;
        Hyper {
            lr: 10f32.powf(-exp),
            lane: self.lane_range[idx],
            dec_const: self.dec_range.0 + v[2] * (self.dec_range.1 - self.dec_range.0),
        }
    }
}
