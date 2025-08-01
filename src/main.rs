use anyhow::Result;
use clap::Parser;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use log::{debug, error, info};
use std::path::Path;
use tokio::{fs, task};

pub mod config;
pub mod data;
pub mod tokenize;
pub mod train;

/// rustai CLI Trainer - Fine-tune models with your own data
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the directory containing training data (UTF-8 text files)
    #[arg(long = "data", short = 'd', alias="input")]
    data_path: String,

    /// Hugging Face model ID to use as base model
    #[arg(long = "model", short = 'm')]
    base_model: String,

    /// Output path for the fine-tuned model
    #[arg(long = "output", short = 'o')]
    output_model: String,

    /// Logging level (default: Error)
    #[arg(long)]
    log_level: Option<log::LevelFilter>,
}

#[tokio::main]
async fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        let dev_env = Path::new("./target/dev-env");
        fs::create_dir_all(&dev_env).await?;
        std::env::set_current_dir(dev_env)?;
    }

    let args = Args::parse();
    // Initialize logging
    pretty_env_logger::env_logger::builder()
        .format_timestamp(None)
        .filter_level(args.log_level.unwrap_or(log::LevelFilter::Error))
        .init();

    info!("🚀 rustai CLI Trainer starting");
    debug!("Data path: {}", args.data_path);
    debug!("Base model: {}", args.base_model);
    debug!("Output model: {}", args.output_model);

    // Validate data path exists
    if !Path::new(&args.data_path).exists() {
        error!("❌ Data path '{}' does not exist", args.data_path);
        std::process::exit(1);
    }

    // Create multi-progress for parallel operations
    let multi_progress = MultiProgress::new();

    // Create progress bars
    let scan_pb = multi_progress.add(ProgressBar::new_spinner());
    scan_pb.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.green} [{elapsed_precise}] {msg}")?,
    );
    scan_pb.set_message("📁 Scanning for text files...");

    let download_pb = multi_progress.add(ProgressBar::new_spinner());
    download_pb.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.blue} [{elapsed_precise}] {msg}")?,
    );
    download_pb.set_message("🔽 Preparing tokenizer...");

    // Run data scanning and tokenizer preparation in parallel
    let data_path_clone = args.data_path.clone();
    let base_model_clone = args.base_model.clone();

    let scan_task = task::spawn_blocking({
        let pb = scan_pb.clone();
        move || {
            pb.enable_steady_tick(std::time::Duration::from_millis(100));
            let result = data::collect_text_files(&data_path_clone);
            pb.finish_with_message("✅ File scanning completed");
            result
        }
    });

    let download_task = task::spawn_blocking({
        let pb = download_pb.clone();
        move || {
            pb.enable_steady_tick(std::time::Duration::from_millis(100));
            let result = tokenize::prepare_tokenizer(&base_model_clone);
            match &result {
                Ok(_) => pb.finish_with_message("✅ Tokenizer ready"),
                Err(e) => {
                    if tokenize::is_authentication_error(e) {
                        pb.finish_with_message("🔐 Authentication required")
                    } else {
                        pb.finish_with_message("❌ Tokenizer download failed")
                    }
                }
            }
            result
        }
    });

    let (text_files_result, tokenizer_result) = tokio::join!(scan_task, download_task);
    let text_files = text_files_result??;
    
    // Handle tokenizer result - may need authentication
    match tokenizer_result? {
        Ok(_) => {
            info!("✅ Found {} text files", text_files.len());
        }
        Err(e) => {
            // Check if this is an authentication error
            if tokenize::is_authentication_error(&e) {
                info!("Model requires authentication, attempting to authenticate...");
                // Try to download with authentication in main thread
                tokenize::download_with_authentication(&args.base_model)?;
                info!("✅ Authentication successful, found {} text files", text_files.len());
            } else {
                // Re-throw non-authentication errors
                return Err(e);
            }
        }
    }

    if text_files.is_empty() {
        error!("❌ No UTF-8 text files found in the data directory");
        std::process::exit(1);
    }

    // Step 2: Tokenize the files
    info!("🔤 Tokenizing files with model '{}'...", args.base_model);
    let tokenized_data = tokenize::tokenize_files(&text_files, &args.base_model)?;
    info!("✅ Tokenized {} sequences", tokenized_data.len());

    // Step 3: Train the model
    info!("🧠 Training model...");
    train::train_model(&args.base_model, tokenized_data, &args.output_model)?;
    info!(
        "✅ Training completed! Model saved to '{}'",
        args.output_model
    );

    info!("🎉 rustai training pipeline completed successfully!");
    Ok(())
}
