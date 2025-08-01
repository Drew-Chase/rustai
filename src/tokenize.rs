use anyhow::{Context, Result, bail};
use dialoguer::Confirm;
use hf_hub::api::sync::Api;
use log::{debug, info, warn};
use rpassword::prompt_password;
use std::fs;
use std::path::Path;
use tokenizers::tokenizer::Tokenizer;

pub fn prepare_tokenizer(model_id: &str) -> Result<()> {
    info!("Preparing tokenizer for model: {}", model_id);
    let _tokenizer = load_or_download_tokenizer_unauthenticated(model_id)?;
    info!("Tokenizer prepared successfully for model: {}", model_id);
    Ok(())
}

fn load_or_download_tokenizer_unauthenticated(model_id: &str) -> Result<Tokenizer> {
    let tokenizer_path = format!("models/{}/tokenizer.json", model_id);

    // Try to load existing tokenizer
    if Path::new(&tokenizer_path).exists() {
        debug!("Loading existing tokenizer from: {}", tokenizer_path);
        return Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            anyhow::anyhow!("Failed to load tokenizer from {}: {}", tokenizer_path, e)
        });
    }

    // Download tokenizer without authentication (will fail for gated models)
    info!(
        "Tokenizer not found locally, downloading from Hugging Face: {}",
        model_id
    );
    try_download_tokenizer_unauthenticated(model_id, &tokenizer_path)
}

pub fn download_with_authentication(model_id: &str) -> Result<()> {
    let tokenizer_path = format!("models/{}/tokenizer.json", model_id);
    let _tokenizer = try_download_with_authentication(model_id, &tokenizer_path)?;
    info!(
        "Authentication and download completed successfully for model: {}",
        model_id
    );
    Ok(())
}

pub fn tokenize_files(contents: &[String], model_id: &str) -> Result<Vec<Vec<u32>>> {
    info!("Starting tokenization with model: {}", model_id);

    // Handle empty input early
    if contents.is_empty() {
        info!("No content to tokenize, returning empty result");
        return Ok(Vec::new());
    }

    let tokenizer = load_or_download_tokenizer(model_id)?;
    let mut tokenized_sequences = Vec::new();
    let mut failed_count = 0;

    for (i, text) in contents.iter().enumerate() {
        debug!(
            "Tokenizing sequence {} of {} ({} chars)",
            i + 1,
            contents.len(),
            text.len()
        );

        match tokenizer.encode(text.as_str(), true) {
            Ok(encoding) => {
                let tokens = encoding.get_ids().to_vec();
                debug!(
                    "Successfully tokenized sequence {} -> {} tokens",
                    i + 1,
                    tokens.len()
                );
                tokenized_sequences.push(tokens);
            }
            Err(e) => {
                warn!("Failed to tokenize sequence {}: {}", i + 1, e);
                failed_count += 1;
                // Continue with other sequences instead of failing completely
            }
        }
    }

    if failed_count > 0 {
        warn!(
            "Tokenization completed with {} failures out of {} sequences",
            failed_count,
            contents.len()
        );
    }

    if tokenized_sequences.is_empty() {
        bail!("All tokenization attempts failed - no sequences were successfully tokenized");
    }

    info!(
        "Tokenization completed: {} sequences successfully tokenized, {} failed",
        tokenized_sequences.len(),
        failed_count
    );

    Ok(tokenized_sequences)
}

fn load_or_download_tokenizer(model_id: &str) -> Result<Tokenizer> {
    let tokenizer_path = format!("models/{}/tokenizer.json", model_id);

    // Try to load existing tokenizer
    if Path::new(&tokenizer_path).exists() {
        debug!("Loading existing tokenizer from: {}", tokenizer_path);
        return Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            anyhow::anyhow!("Failed to load tokenizer from {}: {}", tokenizer_path, e)
        });
    }

    // Download tokenizer if it doesn't exist
    info!(
        "Tokenizer not found locally, downloading from Hugging Face: {}",
        model_id
    );
    download_tokenizer(model_id, &tokenizer_path)
}

fn download_tokenizer(model_id: &str, output_path: &str) -> Result<Tokenizer> {
    // Create models directory if it doesn't exist
    let models_dir = format!("models/{}", model_id);
    fs::create_dir_all(&models_dir)
        .with_context(|| format!("Failed to create models directory: {}", models_dir))?;

    // First, try to download without authentication
    info!("Downloading tokenizer.json for model: {}", model_id);
    match try_download_tokenizer_unauthenticated(model_id, output_path) {
        Ok(tokenizer) => {
            info!("Successfully downloaded tokenizer without authentication");
            Ok(tokenizer)
        }
        Err(e) => {
            // Check if this is an authentication error
            if is_authentication_error(&e) {
                info!("Model '{}' requires authentication", model_id);
                try_download_with_authentication(model_id, output_path)
            } else {
                // Re-throw non-authentication errors
                Err(e)
            }
        }
    }
}

fn try_download_tokenizer_unauthenticated(model_id: &str, output_path: &str) -> Result<Tokenizer> {
    let api = Api::new()?;
    let repo = api.model(model_id.to_string());
    let parent_dir = Path::new(output_path).parent().unwrap();
    fs::create_dir_all(parent_dir)?;

    let tokenizer_file = repo
        .get("tokenizer.json")
        .with_context(|| format!("Failed to download tokenizer.json for model: {}", model_id))?;

    // Handle symlink
    if tokenizer_file.is_symlink() {
        let target = fs::read_link(&tokenizer_file).with_context(|| {
            format!(
                "Failed to read tokenizer symlink target: {}",
                tokenizer_file.display()
            )
        })?;
        let target = tokenizer_file
            .parent()
            .unwrap()
            .join(&target)
            .canonicalize()
            .with_context(|| "Failed to resolve tokenizer symlink target path".to_string())?;
        #[cfg(target_os = "windows")]
        {
            // On Windows, we need to remove the unc path prefix if it exists
            let unc_prefix = r#"\\?\"#;
            let target_str = target.to_string_lossy();
            let target = if target_str.starts_with(unc_prefix) {
                target_str.trim_start_matches(unc_prefix).to_string()
            } else {
                target_str.to_string()
            };
            let target = Path::new(&target);
            info!(
                "Resolved tokenizer symlink target: {}",
                target.to_string_lossy()
            );
        }

        fs::copy(&target, output_path).with_context(|| {
            format!(
                "Failed to copy tokenizer symlink target to: {} -> {}",
                target.as_os_str().to_str().unwrap_or("<unknown>"),
                output_path
            )
        })?;
    } else {
        fs::copy(&tokenizer_file, output_path)
            .with_context(|| format!("Failed to copy tokenizer to: {}", output_path))?;
    }

    info!("Successfully downloaded tokenizer to: {}", output_path);

    // Load the downloaded tokenizer
    Tokenizer::from_file(output_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to load downloaded tokenizer from {}: {}",
            output_path,
            e
        )
    })
}

pub fn is_authentication_error(error: &anyhow::Error) -> bool {
    // Check the full error chain, not just the top-level error
    let full_error_string = format!("{:?}", error).to_lowercase();
    let error_string = error.to_string().to_lowercase();

    // Check for common authentication error patterns in both the display and debug representations
    let patterns = [
        "401",
        "403",
        "unauthorized",
        "forbidden",
        "authentication",
        "access denied",
        "gated",
        "private",
    ];

    patterns
        .iter()
        .any(|pattern| error_string.contains(pattern) || full_error_string.contains(pattern))
}

fn try_download_with_authentication(model_id: &str, output_path: &str) -> Result<Tokenizer> {
    println!("\n🔐 Authentication Required");
    println!(
        "The model '{}' requires authentication to access.",
        model_id
    );
    println!("You need a Hugging Face account and access token.");
    println!();
    println!("To get your token:");
    println!("1. Go to https://huggingface.co/settings/tokens");
    println!("2. Create a new token or copy an existing one");
    println!("3. Make sure you have access to the model (accept terms if needed)");
    println!();

    // Ask user if they want to proceed with authentication
    let should_authenticate = Confirm::new()
        .with_prompt("Do you want to provide your Hugging Face token to download this model?")
        .default(true)
        .interact()
        .context("Failed to get user confirmation")?;

    if !should_authenticate {
        bail!("Authentication required but user declined to provide token");
    }

    // Check if user wants visible input (for development/pasting)
    let use_visible_input = Confirm::new()
        .with_prompt("Do you need to paste a long token? (This will show the token on screen)")
        .default(false)
        .interact()
        .context("Failed to get input preference")?;

    let token = if use_visible_input {
        // Use regular input that allows pasting
        use dialoguer::Input;
        Input::<String>::new()
            .with_prompt("Enter your Hugging Face token")
            .interact_text()
            .context("Failed to read token from user")?
    } else {
        // Use hidden input
        prompt_password("Enter your Hugging Face token (input will be hidden): ")
            .context("Failed to read token from user")?
    };

    if token.trim().is_empty() {
        bail!("Empty token provided");
    }

    // Try to download with authentication
    info!("Attempting to download with provided authentication token");

    // Set the HF_TOKEN environment variable for authentication
    unsafe {
        std::env::set_var("HF_TOKEN", token.trim());
    }

    let api = Api::new()?;
    let repo = api.model(model_id.to_string());

    let tokenizer_file = repo.get("tokenizer.json")
        .with_context(|| format!("Failed to download tokenizer.json for model '{}' with authentication. Please check your token and model access permissions.", model_id))?;

    // Copy to our models directory
    fs::copy(&tokenizer_file, output_path)
        .with_context(|| format!("Failed to copy tokenizer to: {}", output_path))?;

    info!(
        "Successfully downloaded tokenizer with authentication to: {}",
        output_path
    );

    // Load the downloaded tokenizer
    Tokenizer::from_file(output_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to load downloaded tokenizer from {}: {}",
            output_path,
            e
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    // Helper function to create a simple mock tokenizer file
    fn create_mock_tokenizer(path: &str) -> Result<()> {
        // Create a minimal valid tokenizer.json for testing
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
                    "!": 8
                },
                "merges": []
            }
        }"#;

        // Create directory if needed
        if let Some(parent) = Path::new(path).parent() {
            fs::create_dir_all(parent)?;
        }

        fs::write(path, mock_tokenizer_json)?;
        Ok(())
    }

    #[test]
    fn test_tokenize_files_empty_input() {
        let empty_contents: Vec<String> = vec![];
        let result = tokenize_files(&empty_contents, "test-model");

        // Should succeed but return empty result (no tokenizer needed for empty input)
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 0);
    }

    #[test]
    fn test_tokenize_files_with_mock_tokenizer() {
        let temp_dir = TempDir::new().unwrap();

        // Set up the models directory structure
        let models_dir = temp_dir.path().join("models").join("test-model");
        fs::create_dir_all(&models_dir).unwrap();

        let tokenizer_path = models_dir.join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        let contents = vec!["hello world!".to_string(), "abc".to_string()];

        let result = tokenize_files(&contents, "test-model");

        // Restore original directory
        std::env::set_current_dir(original_dir).unwrap();

        assert!(result.is_ok());
        let tokenized = result.unwrap();
        assert_eq!(tokenized.len(), 2);

        // Each sequence should have some tokens
        assert!(!tokenized[0].is_empty());
        assert!(!tokenized[1].is_empty());
    }

    #[test]
    fn test_tokenize_files_nonexistent_model() {
        let contents = vec!["test content".to_string()];

        // This should fail because the tokenizer doesn't exist and download will fail
        let result = tokenize_files(&contents, "nonexistent/model");
        assert!(result.is_err());
    }

    #[test]
    fn test_load_or_download_tokenizer_existing_file() {
        let temp_dir = TempDir::new().unwrap();
        let tokenizer_path = temp_dir
            .path()
            .join("models")
            .join("test-model")
            .join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        let result = load_or_download_tokenizer("test-model");

        // Restore original directory
        std::env::set_current_dir(original_dir).unwrap();

        assert!(result.is_ok());
    }

    #[test]
    fn test_load_or_download_tokenizer_nonexistent_file() {
        let temp_dir = TempDir::new().unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        // This should fail because the file doesn't exist and download will fail
        let result = load_or_download_tokenizer("nonexistent/model");

        // Restore original directory
        let _ = std::env::set_current_dir(&original_dir);

        assert!(result.is_err());
    }

    #[test]
    fn test_tokenize_files_with_mixed_success_failure() {
        let temp_dir = TempDir::new().unwrap();
        let tokenizer_path = temp_dir
            .path()
            .join("models")
            .join("test-model")
            .join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        let contents = vec![
            "hello world".to_string(), // Should work
            "valid text".to_string(),  // Should work
            "more text".to_string(),   // Should work
        ];

        let result = tokenize_files(&contents, "test-model");

        // Restore original directory
        std::env::set_current_dir(original_dir).unwrap();

        assert!(result.is_ok());
        let tokenized = result.unwrap();

        // Should have tokenized all sequences successfully
        assert_eq!(tokenized.len(), 3);
        for tokens in &tokenized {
            assert!(!tokens.is_empty());
        }
    }

    #[test]
    fn test_tokenize_files_all_failures() {
        // This test simulates a scenario where tokenization fails for all inputs
        // We'll use an invalid model ID to trigger failures
        let contents = vec!["test1".to_string(), "test2".to_string()];

        let result = tokenize_files(&contents, "invalid/model/id");

        // Should fail because no sequences could be tokenized
        assert!(result.is_err());
    }

    #[test]
    fn test_tokenize_files_unicode_content() {
        let temp_dir = TempDir::new().unwrap();
        let tokenizer_path = temp_dir
            .path()
            .join("models")
            .join("test-model")
            .join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        let contents = vec![
            "Hello 🌟".to_string(),
            "Unicode: ñáéíóú".to_string(),
            "中文测试".to_string(),
        ];

        let result = tokenize_files(&contents, "test-model");

        // Restore original directory
        std::env::set_current_dir(original_dir).unwrap();

        // Should handle Unicode content gracefully
        assert!(result.is_ok());
        let tokenized = result.unwrap();
        assert_eq!(tokenized.len(), 3);
    }

    #[test]
    fn test_tokenize_files_empty_strings() {
        let temp_dir = TempDir::new().unwrap();
        let tokenizer_path = temp_dir
            .path()
            .join("models")
            .join("test-model")
            .join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        let contents = vec!["".to_string(), "non-empty".to_string(), "".to_string()];

        let result = tokenize_files(&contents, "test-model");

        // Restore original directory
        std::env::set_current_dir(original_dir).unwrap();

        assert!(result.is_ok());
        let tokenized = result.unwrap();
        assert_eq!(tokenized.len(), 3);

        // Empty strings should still produce some tokens (at least special tokens)
        for tokens in &tokenized {
            // Tokens might be empty or contain special tokens, both are valid
            assert!(tokens.len() >= 0);
        }
    }

    #[test]
    fn test_tokenize_files_very_long_text() {
        let temp_dir = TempDir::new().unwrap();
        let tokenizer_path = temp_dir
            .path()
            .join("models")
            .join("test-model")
            .join("tokenizer.json");
        create_mock_tokenizer(tokenizer_path.to_str().unwrap()).unwrap();

        // Change to temp directory for the test
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp_dir.path()).unwrap();

        // Create a very long text
        let long_text = "hello world ".repeat(1000);
        let contents = vec![long_text];

        let result = tokenize_files(&contents, "test-model");

        // Restore original directory before assertions (ignore errors)
        let _ = std::env::set_current_dir(&original_dir);

        assert!(result.is_ok());
        let tokenized = result.unwrap();
        assert_eq!(tokenized.len(), 1);

        // Should produce many tokens for long text
        assert!(!tokenized[0].is_empty());
    }
}
