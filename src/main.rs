// Imports...
use crate::bo::bo::*;
use crate::fourier::{fft::*, split_audio::*};
use crate::nn::helpers::*;
use crate::nn::model::*;
use bincode::config;
use rand::seq::SliceRandom;
use rand::{RngExt, rng};
use std::env;
use std::fs;

// For multi-threading
use rayon::prelude::*;

mod bo;
mod fourier;
mod nn;

// Constants
// Constant used for fouriering and training
const FRAME_SIZE: usize = 2048;
const HOP_SIZE: usize = FRAME_SIZE / 4;
const CUTOFF_FREQ: usize = 8000; // Hz; What frequency to cut off from (for human voices 8k is reasonable)
const SAMPLE_RATE: usize = 44100;
const N_BINS: usize = CUTOFF_FREQ * FRAME_SIZE / SAMPLE_RATE; // Since the lower half mirrors the upper half
const LABELS: [[f32; NUM_CLASSES]; NUM_CLASSES] = [
    [1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 1., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 1., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 1., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 1., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 1., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 1.],
];

const WAV_PATHS: [&str; NUM_CLASSES] = [
    "./Data/free-spoken-digit/wav/0",
    "./Data/free-spoken-digit/wav/1",
    "./Data/free-spoken-digit/wav/2",
    "./Data/free-spoken-digit/wav/3",
    "./Data/free-spoken-digit/wav/4",
    "./Data/free-spoken-digit/wav/5",
    "./Data/free-spoken-digit/wav/6",
    "./Data/free-spoken-digit/wav/7",
    "./Data/free-spoken-digit/wav/8",
    "./Data/free-spoken-digit/wav/9",
];
const TRAINING_SET_PATH: &str = "./Data/AudioMNIST/bin/train.bin";
const VALIDATION_SET_PATH: &str = "./Data/AudioMNIST/bin/validation.bin";
const TEST_SET_PATH: &str = "./Data/AudioMNIST/bin/test.bin";
const ALL_PATH: &str = TEST_SET_PATH;

// Define model parameters
const MEMORY_LANE_SIZE: usize = 128;
const NUM_CLASSES: usize = 10;
const END_BATCH_SIZE: usize = 20;
const INIT_BATCH_SIZE: usize = 8;

// Define training parameters
const LEARNING_RATE: f32 = 0.007; // Initial learning rate
const DEC_CONST: f32 = 0.25;
const MODEL_FILE_PATH: &str = "./Models/mnist-test.bin";
const DATA: [&str; NUM_CLASSES] = [
    "class1.bin",
    "class2.bin",
    "filler",
    "filler",
    "filler",
    "filler",
    "filler",
    "filler",
    "filler",
    "filler",
]; // Data for all classes
const PATIENCE: usize = 5; // How many epochs do you let validation loss be less than a threshold?
const START_EXP: f32 = 1.1; // val loss threshold where exponentially decaying lr should start
const MIN_DELTA: f32 = 1e-4; // If validation loss changes less than this over PATIENCE, training will be aborted
const L2_LAMBDA: f32 = 5e-3;
const MOMENTUM_BETA: f32 = 0.9;
const FREQUENCY_MASK: usize = N_BINS / 10;
const TIME_MASK: usize = 8;
// Use only if using ratio to stop training
// const VAL_THRESHOLD: f32 = 0.9; // Validation loss ratio threshold

// Splits
const SPLIT_DATA: bool = true;
const TRAINING_SPLIT: f32 = 0.7;
const VALIDATION_SPLIT: f32 = 0.2;
const TEST_SPLIT: f32 = 0.1;

// Running parameters
const AUDIO_DIR: &str = "./Data/AudioMNIST/tests/ttest.wav";

// Plotting
const GRAPH_FILE_PATH: &str = "graph.svg";
const LOSS_FILE_PATH: &str = "losses";
const VAL_LOSS_FILE_PATH: &str = "validation_losses";
const LR_FILE_PATH: &str = "lr";

// BO
const GP_FILE_PATH: &str = "gp.bin";
const TRIALS: usize = 30;
const SAMPLES: usize = 500;
const START: usize = 3;
const SIGMA: f64 = 1.;
const ALPHA: f64 = 1.;
const L: f64 = 0.4;

fn main() {
    // Check that splits add up to <= 100%
    const { assert!(VALIDATION_SPLIT + TRAINING_SPLIT + TEST_SPLIT <= 1.) };

    // For handling arguments
    let mut fourier: bool = false;
    let mut training: bool = false;
    let mut run: bool = false;
    let mut train_continue: bool = false;
    let mut plot = false;
    let mut accuracy = false;
    let mut bo = false;
    let mut confuzzle = false;

    // let gp = read_gp(GP_FILE_PATH);
    // println!("Data: {:?}", gp.data);

    let args: Vec<String> = env::args().collect();
    for arg in args {
        match arg.as_str() {
            "fourier" => fourier = true,
            "train" => training = true,
            "run" => run = true,
            "train-continue" => (training, train_continue) = (true, true),
            "plot" => plot = true,
            "accuracy" => accuracy = true,
            "bo" => bo = true,
            "confuzzle" => confuzzle = true,
            _ => {}
        }
    }
    if fourier {
        let mut all_data: Vec<Data> = vec![];
        println!("Going to start processing and collecting all the Data...");
        for x in 0..NUM_CLASSES {
            // Read WAV files
            let mut paths = read_wav_paths(WAV_PATHS[x]);

            // Parallel processing
            let mut data_collection: Vec<Data> = paths
                .par_iter_mut()
                .map(|path| {
                    let mut reader = hound::WavReader::open(path).expect("Failed to open wav");
                    // Split audio
                    let frames = split_audio(unhound(&mut reader), FRAME_SIZE, HOP_SIZE);

                    // Apply Hann windowing algorithm on the windows
                    let hanned = hann(&frames);

                    // Apply Fourier transform on the "Hanned" windows
                    let mut fourier: Matrix = Matrix::initialize();
                    for frame in hanned {
                        let appendix = norm_vec_complex_log(&ft(frame));
                        fourier.append(&appendix[0..N_BINS]);
                    }

                    let global_min = min(&fourier.data);
                    let global_max = max(&fourier.data);
                    minmax(&mut fourier.data, global_min, global_max);

                    // Add the transformed audio to the collection
                    Data {
                        fourier,
                        class: LABELS[x].to_vec(),
                    }
                })
                .collect::<Vec<Data>>();
            all_data.append(&mut data_collection);
        }
        println!("Finished processing and collecting data...");
        if SPLIT_DATA {
            println!("Splitting data...");
            let (training_set, val_set, test_set) = split_data(all_data);
            println!("Data split");

            // Encode
            println!("Encoding training set...");
            let bytes_training: Vec<u8> = bincode::encode_to_vec(&training_set, config::standard())
                .expect("Failed to serialize training set");

            println!("Encoding validation set...");
            let bytes_val: Vec<u8> = bincode::encode_to_vec(&val_set, config::standard())
                .expect("Failed to serialize validation set");

            println!("Encoding test set...");
            let bytes_test: Vec<u8> = bincode::encode_to_vec(&test_set, config::standard())
                .expect("Failed to serialize test set");

            // Write
            fs::write(TRAINING_SET_PATH, bytes_training).expect("Failed to write training set");
            println!("Training set written successfully...");

            println!("Writing training set");
            fs::write(VALIDATION_SET_PATH, bytes_val).expect("Failed to write validation set");
            println!("Validation set written successfully...");

            fs::write(TEST_SET_PATH, bytes_test).expect("Failed to write test set");
            println!("Test set written successfully...");
        } else {
            // Save all of the data
            let bytes: Vec<u8> = bincode::encode_to_vec(&all_data, config::standard())
                .expect("Failed to serialize data collection");
            fs::write(ALL_PATH, bytes).expect("Failed to write");
            println!("Data saved successfully...")
        }
    }
    if training {
        println!("Reading training and validation set...");
        let (mut training_set, validation_set) = if SPLIT_DATA {
            (read_data(TRAINING_SET_PATH), read_data(VALIDATION_SET_PATH))
        } else {
            // Read data from files
            let data = read_all_data(&DATA);
            // Split data into training and validation sets
            let split = split_data(data);
            (split.0, split.1)
        };

        // Create model
        let model = if train_continue {
            // Read and load existing model
            read_model(MODEL_FILE_PATH)
        } else {
            // Create brand-new model
            Model::new(N_BINS, MEMORY_LANE_SIZE, NUM_CLASSES)
        };
        do_training(
            model,
            (&mut training_set, &validation_set),
            TEST_SET_PATH,
            LEARNING_RATE,
            DEC_CONST,
            true,
            true,
        );
    }
    if run {
        // Read WAV file and apply framing
        let mut audio = hound::WavReader::open(AUDIO_DIR).unwrap();
        let frames = split_audio(unhound(&mut audio), FRAME_SIZE, HOP_SIZE);
        // Apply Hann windowing algorithm on the windows
        let hanned = hann(&frames);
        // Apply Fourier transform on the "Hanned" windows
        let mut fouriered: Matrix = Matrix::initialize();
        for frame in hanned {
            let appendix = norm_vec_complex_log(&ft(frame));
            fouriered.append(&appendix[0..N_BINS]);
        }
        let global_min = min(&fouriered.data);
        let global_max = max(&fouriered.data);
        minmax(&mut fouriered.data, global_min, global_max);

        // Read weights
        let model = read_model(MODEL_FILE_PATH);
        let output: Vec<f32> = model.forward(&fouriered);
        println!("Result: {:?}", output)
    }
    if plot {
        let _ = plot_losses(
            LOSS_FILE_PATH,
            VAL_LOSS_FILE_PATH,
            LR_FILE_PATH,
            GRAPH_FILE_PATH,
        );
    }
    if accuracy {
        println!("Reading model...");
        let model = read_model(MODEL_FILE_PATH);
        println!("Reading test set...");
        let data = read_data(TEST_SET_PATH);
        println!("Running the model...");
        println!("Accuracy: {:?}", calc_accuracy(&model, &data));
        // println!("Running the model for validation loss...");
        // println!(
        //     "Validation loss: {:?}",
        //     calculate_validation_loss(&model, &data, None)
        // )
    }
    if bo {
        let ranges: Ranges = Ranges {
            lr_range: (0.2, 3.0),
            lane_range: vec![32, 64, 128],
            dec_range: (0.2, 0.5),
        };
        optimize(&ranges, TRIALS, SAMPLES, START, SIGMA, ALPHA, L);
    }
    if confuzzle {
        println!("Reading model...");
        let model = read_model(MODEL_FILE_PATH);
        println!("Reading test set...");
        let data = read_data(TEST_SET_PATH);
        println!("Running discrete matrix calculation...");
        println!(
            "Discrete matrix: {:?}",
            discretely_confuzzled(&model, &data)
        );
        println!("Running confidence matrix calculation...");
        println!(
            "Confidence matrix: {:?}",
            confidently_confuzzled(&model, &data)
        );
    }
}
