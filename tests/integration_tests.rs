use rustai::{data, tokenize, train, config};
use tempfile::TempDir;
use std::fs;
use anyhow::Result;

// Helper function to create a mock tokenizer file
fn create_mock_tokenizer(path: &str) -> Result<()> {
    let mock_tokenizer_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0,
                "b": 1,
                "c": 2,
                "d": 3,
                "e": 4,
                "hello": 5,
                "world": 6,
                " ": 7,
                "!": 8,
                "test": 9,
                "rust": 10,
                "code": 11
            },
            "merges": []
        }
    }"#;

    if let Some(parent) = std::path::Path::new(path).parent() {
        fs::create_dir_all(parent)?;
    }

    fs::write(path, mock_tokenizer_json)?;
    Ok(())
}

#[test]
fn test_full_pipeline_integration() {
    // Set up temporary directories
    let temp_dir = TempDir::new().unwrap();
    let temp_path = temp_dir.path();
    
    // Create test data directory with sample files
    let data_dir = temp_path.join("../target/dev-env/test_data");
    fs::create_dir_all(&data_dir).unwrap();
    
    // Create sample training files
    fs::write(data_dir.join("file1.txt"), "Hello world! This is a test file.").unwrap();
    fs::write(data_dir.join("file2.rs"), "fn main() { println!(\"Hello, Rust!\"); }").unwrap();
    fs::write(data_dir.join("file3.md"), "# Test Document\n\nThis is a markdown file.").unwrap();
    
    // Create subdirectory with more files
    let sub_dir = data_dir.join("subdir");
    fs::create_dir_all(&sub_dir).unwrap();
    fs::write(sub_dir.join("nested.txt"), "Nested file content").unwrap();
    
    // Set up models directory and mock tokenizer
    let models_dir = temp_path.join("models").join("test-model");
    fs::create_dir_all(&models_dir).unwrap();
    let tokenizer_path = models_dir.join("tokenizer.json");
    create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();
    
    // Set up output directory
    let output_dir = temp_path.join("output");
    fs::create_dir_all(&output_dir).unwrap();
    let output_path = output_dir.join("trained_model.bin");
    
    // Change to temp directory for the test
    let original_dir = std::env::current_dir().unwrap();
    std::env::set_current_dir(temp_path).unwrap();
    
    // Step 1: Collect text files
    let text_files = data::collect_text_files(data_dir.to_str().unwrap()).unwrap();
    assert_eq!(text_files.len(), 4); // Should find all 4 files
    
    // Verify content was collected correctly
    assert!(text_files.contains(&"Hello world! This is a test file.".to_string()));
    assert!(text_files.contains(&"fn main() { println!(\"Hello, Rust!\"); }".to_string()));
    assert!(text_files.contains(&"# Test Document\n\nThis is a markdown file.".to_string()));
    assert!(text_files.contains(&"Nested file content".to_string()));
    
    // Step 2: Tokenize the files (tokenizer already set up above)
    let tokenized_data = tokenize::tokenize_files(&text_files, "test-model").unwrap();
    assert_eq!(tokenized_data.len(), 4); // Should tokenize all files
    
    // Verify tokenization produced tokens
    for tokens in &tokenized_data {
        assert!(!tokens.is_empty(), "Each file should produce at least some tokens");
    }
    
    // Step 3: Train the model
    let result = train::train_model("test-model", tokenized_data, output_path.to_str().unwrap());
    assert!(result.is_ok(), "Training should complete successfully");
    
    // Verify output file was created
    assert!(output_path.exists(), "Output model file should be created");
    
    // Restore original directory
    std::env::set_current_dir(original_dir).unwrap();
}

#[test]
fn test_pipeline_with_empty_data_directory() {
    let temp_dir = TempDir::new().unwrap();
    let temp_path = temp_dir.path();
    
    // Create empty data directory
    let data_dir = temp_path.join("empty_data");
    fs::create_dir_all(&data_dir).unwrap();
    
    // Step 1: Try to collect text files from empty directory
    let text_files = data::collect_text_files(data_dir.to_str().unwrap()).unwrap();
    assert_eq!(text_files.len(), 0);
    
    // Step 2: Try to tokenize empty dataset
    let tokenized_data = tokenize::tokenize_files(&text_files, "test-model").unwrap();
    assert_eq!(tokenized_data.len(), 0);
    
    // Step 3: Try to train with empty dataset (should fail)
    let output_path = temp_path.join("output.bin");
    let result = train::train_model("test-model", tokenized_data, output_path.to_str().unwrap());
    assert!(result.is_err(), "Training with empty dataset should fail");
}

#[test]
fn test_pipeline_with_binary_files() {
    let temp_dir = TempDir::new().unwrap();
    let temp_path = temp_dir.path();
    
    // Create data directory with mixed files
    let data_dir = temp_path.join("mixed_data");
    fs::create_dir_all(&data_dir).unwrap();
    
    // Create valid UTF-8 files
    fs::write(data_dir.join("valid1.txt"), "Valid UTF-8 content").unwrap();
    fs::write(data_dir.join("valid2.txt"), "More valid content").unwrap();
    
    // Create binary files (invalid UTF-8)
    fs::write(data_dir.join("binary1.bin"), &[0xFF, 0xFE, 0x00, 0x01]).unwrap();
    fs::write(data_dir.join("binary2.exe"), &[0x4D, 0x5A, 0x90, 0x00]).unwrap();
    
    // Step 1: Collect text files (should skip binary files)
    let text_files = data::collect_text_files(data_dir.to_str().unwrap()).unwrap();
    assert_eq!(text_files.len(), 2); // Should only collect valid UTF-8 files
    
    assert!(text_files.contains(&"Valid UTF-8 content".to_string()));
    assert!(text_files.contains(&"More valid content".to_string()));
}

#[test]
fn test_config_integration() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("test_config.toml");
    
    // Create a custom configuration
    let custom_config = config::TrainingConfig::new(0.001, 16, 5, 1024);
    
    // Save configuration
    assert!(custom_config.save_to_file(config_path.to_str().unwrap()).is_ok());
    
    // Load configuration
    let loaded_config = config::TrainingConfig::from_file(config_path.to_str().unwrap()).unwrap();
    
    // Verify configuration matches
    assert_eq!(loaded_config.learning_rate, 0.001);
    assert_eq!(loaded_config.batch_size, 16);
    assert_eq!(loaded_config.epochs, 5);
    assert_eq!(loaded_config.max_sequence_length, 1024);
    
    // Validate configuration
    assert!(loaded_config.validate().is_ok());
}

#[test]
fn test_error_handling_integration() {
    // Test nonexistent data directory
    let result = data::collect_text_files("/nonexistent/directory");
    assert!(result.is_err(), "Should fail with nonexistent directory");
    
    // Test tokenization with invalid model
    let text_files = vec!["test content".to_string()];
    let result = tokenize::tokenize_files(&text_files, "invalid/model");
    assert!(result.is_err(), "Should fail with invalid model");
    
    // Test training with empty dataset
    let empty_dataset: Vec<Vec<u32>> = vec![];
    let temp_dir = TempDir::new().unwrap();
    let output_path = temp_dir.path().join("output.bin");
    let result = train::train_model("test-model", empty_dataset, output_path.to_str().unwrap());
    assert!(result.is_err(), "Should fail with empty dataset");
}

#[test]
fn test_unicode_handling_integration() {
    let temp_dir = TempDir::new().unwrap();
    let temp_path = temp_dir.path();
    
    // Create data directory with Unicode files
    let data_dir = temp_path.join("unicode_data");
    fs::create_dir_all(&data_dir).unwrap();
    
    // Create files with various Unicode content
    fs::write(data_dir.join("emoji.txt"), "Hello 🌟 🦀 🚀").unwrap();
    fs::write(data_dir.join("accents.txt"), "Café, naïve, résumé").unwrap();
    fs::write(data_dir.join("chinese.txt"), "你好世界").unwrap();
    fs::write(data_dir.join("arabic.txt"), "مرحبا بالعالم").unwrap();
    
    // Set up mock tokenizer
    let models_dir = temp_path.join("models").join("unicode-model");
    fs::create_dir_all(&models_dir).unwrap();
    let tokenizer_path = models_dir.join("tokenizer.json");
    create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();
    
    // Test data collection (no need to change directory)
    let text_files = data::collect_text_files(data_dir.to_str().unwrap()).unwrap();
    assert_eq!(text_files.len(), 4);
    
    // Verify Unicode content was preserved
    assert!(text_files.contains(&"Hello 🌟 🦀 🚀".to_string()));
    assert!(text_files.contains(&"Café, naïve, résumé".to_string()));
    assert!(text_files.contains(&"你好世界".to_string()));
    assert!(text_files.contains(&"مرحبا بالعالم".to_string()));
    
    // Change to temp directory only for tokenization
    let original_dir = std::env::current_dir().unwrap();
    std::env::set_current_dir(temp_path).unwrap();
    
    // Test tokenization with Unicode content
    let tokenized_data = tokenize::tokenize_files(&text_files, "unicode-model").unwrap();
    assert_eq!(tokenized_data.len(), 4);
    
    // Restore original directory immediately
    std::env::set_current_dir(original_dir).unwrap();
}

#[test]
fn test_large_dataset_integration() {
    let temp_dir = TempDir::new().unwrap();
    let temp_path = temp_dir.path();
    
    // Create data directory with many files
    let data_dir = temp_path.join("large_data");
    fs::create_dir_all(&data_dir).unwrap();
    
    // Create multiple files with varying content sizes
    for i in 0..50 {
        let content = format!("File {} content: {}", i, "test data ".repeat(i + 1));
        fs::write(data_dir.join(format!("file_{}.txt", i)), content).unwrap();
    }
    
    // Create nested directories
    for dir_i in 0..5 {
        let sub_dir = data_dir.join(format!("subdir_{}", dir_i));
        fs::create_dir_all(&sub_dir).unwrap();
        
        for file_i in 0..10 {
            let content = format!("Nested file {}-{}: content", dir_i, file_i);
            fs::write(sub_dir.join(format!("nested_{}_{}.txt", dir_i, file_i)), content).unwrap();
        }
    }
    
    // Test data collection
    let text_files = data::collect_text_files(data_dir.to_str().unwrap()).unwrap();
    assert_eq!(text_files.len(), 100); // 50 root files + 50 nested files
    
    // Verify we have different content lengths
    let mut lengths: Vec<usize> = text_files.iter().map(|s| s.len()).collect();
    lengths.sort();
    assert!(lengths[0] < lengths[lengths.len() - 1], "Should have varying content lengths");
}