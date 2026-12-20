use bincode::config;
use plotters::prelude::*;
use std::fs::OpenOptions;
use std::io::Write;

// This is a file full of helper stuff because main.rs is getting too cluttered at this point
use crate::*;

pub fn calculate_validation_loss(
    model: &Model,
    validation_set: &[Data],
    file_path: Option<&String>,
) -> f32 {
    let validation_loss = validation_set
        .par_iter()
        .map(|data| loss(&model.forward(&data.fourier), &data.class))
        .sum::<f32>()
        / (validation_set.len() as f32);

    if let Some(x) = file_path {
        let mut file = OpenOptions::new()
            .create(true) // creates if there is none
            .append(true) // Appends new writes to the end of file
            .open(x)
            .expect("Failed to open file");
        writeln!(file, "{}", validation_loss).expect("Ran into issue writing val loss");
    }
    validation_loss
}

pub fn train(
    batch_size: usize,
    learning_rate: f32,
    training_set: &[Data],
    model: &mut Model,
    loss_file_path: Option<&String>,
) {
    if batch_size == 1 {
        // Train the model on training set
        for data in training_set {
            let (fourier, class) = (&data.fourier, &data.class);
            let (hidden_states, output) = model.train_forward(fourier);
            let loss = model.gitgud(&learning_rate, &output, class, &hidden_states);

            if let Some(x) = loss_file_path {
                let mut file = OpenOptions::new()
                    .create(true) // creates if there is none
                    .append(true) // Appends new writes to the end of file
                    .open(x)
                    .expect("Failed to open file");
                writeln!(file, "{:?}", loss).expect("Ran into issue writing loss");
            } else {
                println!("Loss: {}", loss)
            }
        }
    } else {
        let chunks = training_set.chunks(batch_size).collect::<Vec<&[Data]>>();

        let mut all_states = Vec::with_capacity(batch_size);
        let mut all_output = Vec::with_capacity(batch_size);
        let mut all_actual = Vec::with_capacity(batch_size);
        let a = model.memory_lane_size;
        let mut shadow_gradient = [
            Matrix::new(a, a + training_set[0].fourier.columns),
            Matrix::new(a, a + training_set[0].fourier.columns),
            Matrix::new(a, a + training_set[0].fourier.columns),
            Matrix::new(a, a + training_set[0].fourier.columns),
        ];

        for batch in &chunks {
            // Clear vectors
            all_states.clear();
            all_output.clear();
            all_actual.clear();

            let model_ref = &model;

            let results: Vec<_> = batch
                .par_iter()
                .map(|data| {
                    let mut ngjuweomnj = data.fourier.clone();
                    ngjuweomnj.mask(TIME_MASK, FREQUENCY_MASK);
                    let (hidden_states, output) = model_ref.train_forward(&ngjuweomnj);
                    (hidden_states, output, data.class.clone())
                })
                .collect();

            for (states, output, actual) in results {
                all_states.push(states);
                all_actual.push(actual);
                all_output.push(output.to_vec());
            }

            let loss = model.gitgud_batched(
                &learning_rate,
                &all_output,
                &all_actual,
                &all_states,
                &mut shadow_gradient,
            );

            assert!(!loss.is_nan(), "Loss is NaN");

            if let Some(x) = loss_file_path {
                let mut file = OpenOptions::new()
                    .create(true) // creates if there is none
                    .append(true) // Appends new writes to the end of file
                    .open(x)
                    .expect("Failed to open file");
                writeln!(file, "{}", loss).expect("Ran into issue writing avg loss");
            } else {
                println!("Average loss: {}", loss)
            }
        }
    }
}

pub fn calc_new_lr_exp(initial_learning_rate: f32, dec_const: f32, epoch: i64) -> f32 {
    initial_learning_rate * (-(epoch as f32) * dec_const).exp()
}

fn read_floats(path: &str) -> Vec<f32> {
    fs::read_to_string(path)
        .expect("Failed to open file")
        .lines()
        .map(|line| line.trim().parse::<f32>().expect("Failed to parse number"))
        .collect()
}

// LLM-generated
pub fn plot_losses(
    losses_file_path: &str,
    val_losses_file_path: &str,
    lr_file_path: &str,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Use SVGBackend for infinitely scalable vector graphics (no pixelation!)
    let root = SVGBackend::new(output_path, (1000, 600)).into_drawing_area();
    root.fill(&WHITE)?;

    // Read files
    let train_losses = read_floats(losses_file_path);
    let val_losses = read_floats(val_losses_file_path);
    let lr_values = read_floats(lr_file_path);

    // Val losses include the pre-training point (epoch 0),
    // so the number of trained epochs is one less than the number of entries.
    let num_epochs = val_losses
        .len()
        .max(lr_values.len())
        .saturating_sub(1)
        .max(1);
    let num_steps = train_losses.len();

    // Find min and max values for Losses (Primary Y-axis)
    let loss_values: Vec<f32> = train_losses
        .iter()
        .chain(val_losses.iter())
        .cloned()
        .collect();
    let min_loss = loss_values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_loss = loss_values
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);

    // Find min and max values for Learning Rate (Secondary Y-axis)
    let min_lr = lr_values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_lr = lr_values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Set up chart with a right Y-label area for the dual axis
    let mut chart = ChartBuilder::on(&root)
        .caption(
            "Training Loss, Validation Loss & Learning Rate",
            ("sans-serif", 20),
        )
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .right_y_label_area_size(50) // Space for the right-hand Y-axis
        .build_cartesian_2d(0f32..num_epochs as f32, min_loss..max_loss)?
        .set_secondary_coord(0f32..num_epochs as f32, min_lr..max_lr);

    // Configure primary mesh (Losses on the left)
    chart
        .configure_mesh()
        .x_labels(num_epochs.min(20))
        .x_desc("Epochs")
        .y_desc("Loss")
        .label_style(("sans-serif", 12))
        .draw()?;

    // Configure secondary mesh (Learning Rate on the right)
    chart
        .configure_secondary_axes()
        .y_desc("Learning Rate")
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .label_style(("sans-serif", 12))
        .draw()?;

    // Plot training loss (Primary axis)
    chart
        .draw_series(LineSeries::new(
            train_losses.iter().enumerate().map(|(i, &y)| {
                let epoch_x = ((i + 1) as f32) * (num_epochs as f32) / (num_steps as f32);
                (epoch_x, y)
            }),
            &BLUE.mix(0.6),
        ))?
        .label("Train Loss")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE.mix(0.6)));

    // Plot validation loss (Primary axis), starting at epoch 0
    chart
        .draw_series(LineSeries::new(
            val_losses.iter().enumerate().map(|(j, &y)| (j as f32, y)),
            &RED,
        ))?
        .label("Val Loss")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));

    // Plot learning rate (Secondary axis on the right)
    chart
        .draw_secondary_series(LineSeries::new(
            lr_values.iter().enumerate().map(|(j, &y)| (j as f32, y)),
            &GREEN,
        ))?
        .label("Learning Rate")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], GREEN));

    // Draw the legend box
    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .label_font(("sans-serif", 12))
        .draw()?;

    root.present()?;
    println!("Graph saved successfully as {}!", output_path);
    Ok(())
}

pub fn save_model(model: &Model, path: &str) {
    let bytes = bincode::encode_to_vec(model, config::standard()).expect("Failed to encode model");
    fs::write(path, bytes).expect("Failed to write file");
}

// For testing and graphing things
pub fn write_to_file(path: &str, content: &str) {
    let mut file = OpenOptions::new()
        .create(true) // creates if there is none
        .append(true) // Appends new writes to the end of file
        .open(path)
        .expect("Failed to open file");
    writeln!(file, "{}", content).expect("Ran into issue writing loss");
}

pub fn split_data(mut data_collection: Vec<Data>) -> (Vec<Data>, Vec<Data>, Vec<Data>) {
    let mut rng = rng();
    data_collection.shuffle(&mut rng);

    // Find split indices
    let train_count = (data_collection.len() as f32 * TRAINING_SPLIT).round() as usize;
    let val_count = (data_collection.len() as f32 * VALIDATION_SPLIT).round() as usize;

    // Split the data
    let training_set = data_collection.drain(0..train_count).collect::<Vec<Data>>();
    let validation_set = data_collection.drain(0..val_count).collect::<Vec<Data>>();
    (training_set, validation_set, data_collection)
}

pub fn read_all_data(paths: &[&str; NUM_CLASSES]) -> Vec<Data> {
    let mut data_collection: Vec<Data> = vec![];
    for path in paths {
        let bytes = fs::read(path).expect("Failed to read file");
        let (data_collection_temp, _): (Vec<Data>, usize) =
            bincode::decode_from_slice(&bytes, config::standard()).expect("Failed to decode file");
        data_collection.extend(data_collection_temp);
    }
    data_collection
}

#[allow(dead_code)]
pub fn kill_no_kill_ratios(validation_losses: &[f32; PATIENCE], threshold: f32) -> bool {
    validation_losses
        .windows(2)
        .map(|w| w[0] / w[1])
        .sum::<f32>()
        / ((PATIENCE - 1) as f32)
        < threshold
}

pub fn calc_accuracy(model: &Model, validation_set: &[Data]) -> f32 {
    let sum = validation_set
        .par_iter()
        // Run the model on every piece of data in the dataset and filter
        // only the ones where it was correct
        .filter(|data| {
            let output = model.forward(&data.fourier);
            // find max index
            let max_index = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1)) // Finds maximum value
                .map(|(i, _)| i) //
                .unwrap();

            // Find index where target is 1.
            let target_index = data
                .class
                .iter()
                .position(|&x| x > 0.5)
                .expect("Target class not found or floating point error");

            // Compare the two indices
            max_index == target_index
        })
        // Count how many times the model was right
        .count() as f32;

    // Average
    sum / (validation_set.len() as f32)
}

pub fn read_model(model_path: &str) -> Model {
    let bytes = fs::read(model_path).expect("Failed to read file");
    let (model, _): (Model, usize) =
        bincode::decode_from_slice(&bytes, config::standard()).expect("Failed to decode");
    model
}

pub fn read_data(path: &str) -> Vec<Data> {
    let mut data_collection: Vec<Data> = vec![];
    let bytes = fs::read(path).expect("Failed to read file");
    let (data_collection_temp, _): (Vec<Data>, usize) =
        bincode::decode_from_slice(&bytes, config::standard()).expect("Failed to decode file");
    data_collection.extend(data_collection_temp);
    data_collection
}

pub fn discretely_confuzzled(model: &Model, data: &[Data]) -> [[f32; NUM_CLASSES]; NUM_CLASSES] {
    let stuff: Vec<(usize, usize)> = data
        .par_iter()
        .map(|d| {
            let output = model.forward(&d.fourier);
            (
                d.class.iter().position(|&x| x > 0.5).unwrap(),
                output
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(index, _)| index)
                    .unwrap(),
            )
        })
        .collect();
    let mut out = [[0.; NUM_CLASSES]; NUM_CLASSES];
    for (actual, predicted) in stuff {
        out[actual][predicted] += 1.;
    }
    out
}

pub fn confidently_confuzzled(model: &Model, data: &[Data]) -> [[f32; NUM_CLASSES]; NUM_CLASSES] {
    let stuff: Vec<(usize, Vec<f32>)> = data
        .par_iter()
        .map(|d| {
            let output = model.forward(&d.fourier);
            (d.class.iter().position(|&x| x > 0.5).unwrap(), output)
        })
        .collect();
    let mut result = [[0.; NUM_CLASSES]; NUM_CLASSES];
    for (actual, predicted) in stuff {
        result[actual] = add(&result[actual], &predicted)
            .try_into()
            .expect("Added vector does not have same dimensions as NUM_CLASSES");
    }
    result
}

pub fn do_training(
    mut model: Model,
    sets: (&mut [Data], &[Data]),
    test_set_path: &str,
    learning_rate: f32,
    dec_const: f32,
    verbose: bool,
    save: bool,
) -> f32 {
    let training_set = sets.0;
    let validation_set = sets.1;
    let rng = &mut rng();
    // Initializing dynamic constants for loop
    let mut running = true; // Always leave this! Even if you're testing!
    let mut epoch = 0;
    let mut current_lr = learning_rate;
    let mut loss_window = [f32::INFINITY; PATIENCE];
    let mut best_val_loss: f32 = f32::INFINITY;
    let mut batch_size = INIT_BATCH_SIZE;
    let mut best_model: Model = Model::initialize();

    if verbose {
        println!("Starting training...");
    }

    while running {
        // For testing:
        // for _ in 0..20 {
        // For graphing + information: Write lr to file
        if save {
            write_to_file(LR_FILE_PATH, &current_lr.to_string());
        }

        // Calculate validation loss after every epoch
        let validation_loss = calculate_validation_loss(
            &model,
            validation_set,
            Some(&VAL_LOSS_FILE_PATH.to_string()),
        );

        // Save checkpoint if current val loss is the best
        if validation_loss < best_val_loss {
            if save {
                save_model(&model, MODEL_FILE_PATH);
                best_val_loss = validation_loss;
            }
            best_model = model.clone();
        }

        // Terminate if current val loss is worse than any before it
        if loss_window
            .iter()
            .filter(|&x| x - validation_loss < MIN_DELTA)
            .count()
            == PATIENCE
        {
            if verbose {
                println!("Validation loss {}", validation_loss);
                println!("Model in danger of overfitting/underperforming, terminating training");
            }
            running = false;
            break;
        }

        // To kill or not to kill...
        // If using ratios:
        // running = !kill_no_kill_ratios(&loss_window, VAL_THRESHOLD);

        // Shift window and add newest val loss
        loss_window.rotate_left(1);
        loss_window[PATIENCE - 1] = validation_loss;

        if verbose {
            println!(
                "Validation loss: {}, ∆: {}",
                validation_loss,
                validation_loss - loss_window[PATIENCE - 2]
            );
        }

        // Modify learning rate
        if validation_loss < START_EXP {
            current_lr = calc_new_lr_exp(LEARNING_RATE, dec_const, epoch);
            if epoch == 0 {
                if verbose {
                    println!("Threshold passed! Doubled learning rate and batch size!");
                }
                current_lr *= 2.;
                batch_size = END_BATCH_SIZE;
            }
            epoch += 1;
        }

        // Shuffle training set every epoch
        training_set.shuffle(rng);

        // Train the model for one epoch, i.e. once through all of the training set
        train(
            batch_size,
            current_lr,
            training_set,
            &mut model,
            Some(&LOSS_FILE_PATH.to_string()),
        );
    }
    if verbose {
        println!(
            "Training stopped. Reason: {}",
            if running {
                "Inexplicable... Perhaps some bits were flipped cosmically..."
            } else {
                "Validation loss difference did not meet expectations..."
            }
        );
    }
    // Load test set for accuracy calculation (more memory-friendly maybe)
    let test_set = if SPLIT_DATA {
        &read_data(test_set_path)
    } else {
        validation_set
    };

    let accuracy = calc_accuracy(&best_model, test_set);

    if verbose {
        // Print accuracy
        println!("Accuracy: {}", accuracy);
    }
    accuracy
}
pub fn load_sets() -> (Vec<Data>, Vec<Data>) {
    if SPLIT_DATA {
        (read_data(TRAINING_SET_PATH), read_data(VALIDATION_SET_PATH))
    } else {
        let split = split_data(read_all_data(&DATA));
        (split.0, split.1)
    }
}
