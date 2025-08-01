use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use log::{info, debug, warn};
use anyhow::{Result, Context};

/// Configuration structure for training parameters
/// Can be loaded from TOML files or used with defaults
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TrainingConfig {
    pub learning_rate: f32,
    pub batch_size: usize,
    pub epochs: usize,
    pub max_sequence_length: usize,
    pub warmup_steps: Option<usize>,
    pub save_steps: Option<usize>,
    pub gradient_accumulation_steps: Option<usize>,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-4,
            batch_size: 8,
            epochs: 3,
            max_sequence_length: 512,
            warmup_steps: Some(100),
            save_steps: Some(500),
            gradient_accumulation_steps: Some(1),
        }
    }
}

impl TrainingConfig {
    /// Load configuration from a TOML file
    /// Falls back to default configuration if file doesn't exist or can't be parsed
    pub fn from_file(path: &str) -> Result<Self> {
        if !Path::new(path).exists() {
            info!("Configuration file '{}' not found, using default configuration", path);
            return Ok(Self::default());
        }

        info!("Loading training configuration from: {}", path);
        
        let config_content = fs::read_to_string(path)
            .with_context(|| format!("Failed to read configuration file: {}", path))?;

        let config: TrainingConfig = toml::from_str(&config_content)
            .with_context(|| format!("Failed to parse TOML configuration from: {}", path))?;

        debug!("Successfully loaded configuration: {:?}", config);
        
        // Validate configuration
        config.validate()?;
        
        info!("Configuration loaded and validated successfully");
        Ok(config)
    }

    /// Create a new configuration with custom parameters
    pub fn new(
        learning_rate: f32,
        batch_size: usize,
        epochs: usize,
        max_sequence_length: usize,
    ) -> Self {
        Self {
            learning_rate,
            batch_size,
            epochs,
            max_sequence_length,
            ..Default::default()
        }
    }

    /// Save configuration to a TOML file
    pub fn save_to_file(&self, path: &str) -> Result<()> {
        info!("Saving configuration to: {}", path);
        
        let toml_content = toml::to_string_pretty(self)
            .context("Failed to serialize configuration to TOML")?;

        // Create directory if it doesn't exist
        if let Some(parent) = Path::new(path).parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create config directory: {}", parent.display()))?;
        }

        fs::write(path, toml_content)
            .with_context(|| format!("Failed to write configuration file: {}", path))?;

        info!("Configuration saved successfully to: {}", path);
        Ok(())
    }

    /// Validate configuration parameters
    pub fn validate(&self) -> Result<()> {
        if self.learning_rate <= 0.0 {
            anyhow::bail!("Learning rate must be positive, got: {}", self.learning_rate);
        }

        if self.batch_size == 0 {
            anyhow::bail!("Batch size must be greater than 0, got: {}", self.batch_size);
        }

        if self.epochs == 0 {
            anyhow::bail!("Number of epochs must be greater than 0, got: {}", self.epochs);
        }

        if self.max_sequence_length == 0 {
            anyhow::bail!("Max sequence length must be greater than 0, got: {}", self.max_sequence_length);
        }

        if let Some(warmup_steps) = self.warmup_steps {
            if warmup_steps > 10000 {
                warn!("Warmup steps is quite high: {}", warmup_steps);
            }
        }

        if let Some(gradient_accumulation_steps) = self.gradient_accumulation_steps {
            if gradient_accumulation_steps == 0 {
                anyhow::bail!("Gradient accumulation steps must be greater than 0, got: {}", gradient_accumulation_steps);
            }
        }

        debug!("Configuration validation passed");
        Ok(())
    }

    /// Generate a sample configuration file for users
    pub fn generate_sample_config(path: &str) -> Result<()> {
        let sample_config = Self::default();
        sample_config.save_to_file(path)?;
        info!("Sample configuration file generated at: {}", path);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    use std::fs;

    #[test]
    fn test_default_config() {
        let config = TrainingConfig::default();
        assert_eq!(config.learning_rate, 1e-4);
        assert_eq!(config.batch_size, 8);
        assert_eq!(config.epochs, 3);
        assert_eq!(config.max_sequence_length, 512);
        assert_eq!(config.warmup_steps, Some(100));
        assert_eq!(config.save_steps, Some(500));
        assert_eq!(config.gradient_accumulation_steps, Some(1));
    }

    #[test]
    fn test_new_config() {
        let config = TrainingConfig::new(0.001, 16, 5, 1024);
        assert_eq!(config.learning_rate, 0.001);
        assert_eq!(config.batch_size, 16);
        assert_eq!(config.epochs, 5);
        assert_eq!(config.max_sequence_length, 1024);
        // Should use defaults for optional fields
        assert_eq!(config.warmup_steps, Some(100));
        assert_eq!(config.save_steps, Some(500));
        assert_eq!(config.gradient_accumulation_steps, Some(1));
    }

    #[test]
    fn test_config_validation_valid() {
        let config = TrainingConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_validation_invalid_learning_rate() {
        let mut config = TrainingConfig::default();
        config.learning_rate = 0.0;
        assert!(config.validate().is_err());
        
        config.learning_rate = -0.1;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_batch_size() {
        let mut config = TrainingConfig::default();
        config.batch_size = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_epochs() {
        let mut config = TrainingConfig::default();
        config.epochs = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_sequence_length() {
        let mut config = TrainingConfig::default();
        config.max_sequence_length = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_gradient_accumulation() {
        let mut config = TrainingConfig::default();
        config.gradient_accumulation_steps = Some(0);
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_save_and_load_config() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("test_config.toml");
        let config_path_str = config_path.to_str().unwrap();

        // Create a custom config
        let original_config = TrainingConfig::new(0.002, 32, 10, 2048);
        
        // Save config
        assert!(original_config.save_to_file(config_path_str).is_ok());
        
        // Load config
        let loaded_config = TrainingConfig::from_file(config_path_str).unwrap();
        
        // Verify they match
        assert_eq!(loaded_config.learning_rate, 0.002);
        assert_eq!(loaded_config.batch_size, 32);
        assert_eq!(loaded_config.epochs, 10);
        assert_eq!(loaded_config.max_sequence_length, 2048);
    }

    #[test]
    fn test_load_config_nonexistent_file() {
        // Should return default config when file doesn't exist
        let result = TrainingConfig::from_file("/nonexistent/config.toml").unwrap();
        let default_config = TrainingConfig::default();
        
        assert_eq!(result.learning_rate, default_config.learning_rate);
        assert_eq!(result.batch_size, default_config.batch_size);
        assert_eq!(result.epochs, default_config.epochs);
        assert_eq!(result.max_sequence_length, default_config.max_sequence_length);
    }

    #[test]
    fn test_load_config_invalid_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("invalid_config.toml");
        
        // Write invalid TOML
        fs::write(&config_path, "invalid toml content [[[").unwrap();
        
        let result = TrainingConfig::from_file(config_path.to_str().unwrap());
        assert!(result.is_err());
    }

    #[test]
    fn test_load_config_partial_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("partial_config.toml");
        
        // Write partial TOML (missing some fields)
        let partial_toml = r#"
learning_rate = 0.005
batch_size = 64
"#;
        fs::write(&config_path, partial_toml).unwrap();
        
        let result = TrainingConfig::from_file(config_path.to_str().unwrap());
        // Should fail because required fields are missing
        assert!(result.is_err());
    }

    #[test]
    fn test_load_config_complete_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("complete_config.toml");
        
        // Write complete TOML
        let complete_toml = r#"
learning_rate = 0.005
batch_size = 64
epochs = 7
max_sequence_length = 1024
warmup_steps = 200
save_steps = 1000
gradient_accumulation_steps = 2
"#;
        fs::write(&config_path, complete_toml).unwrap();
        
        let config = TrainingConfig::from_file(config_path.to_str().unwrap()).unwrap();
        assert_eq!(config.learning_rate, 0.005);
        assert_eq!(config.batch_size, 64);
        assert_eq!(config.epochs, 7);
        assert_eq!(config.max_sequence_length, 1024);
        assert_eq!(config.warmup_steps, Some(200));
        assert_eq!(config.save_steps, Some(1000));
        assert_eq!(config.gradient_accumulation_steps, Some(2));
    }

    #[test]
    fn test_generate_sample_config() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("sample_config.toml");
        let config_path_str = config_path.to_str().unwrap();
        
        // Generate sample config
        assert!(TrainingConfig::generate_sample_config(config_path_str).is_ok());
        
        // Verify file was created and can be loaded
        assert!(config_path.exists());
        let loaded_config = TrainingConfig::from_file(config_path_str).unwrap();
        let default_config = TrainingConfig::default();
        
        assert_eq!(loaded_config.learning_rate, default_config.learning_rate);
        assert_eq!(loaded_config.batch_size, default_config.batch_size);
    }

    #[test]
    fn test_config_clone() {
        let config = TrainingConfig::default();
        let cloned_config = config.clone();
        
        assert_eq!(config.learning_rate, cloned_config.learning_rate);
        assert_eq!(config.batch_size, cloned_config.batch_size);
        assert_eq!(config.epochs, cloned_config.epochs);
        assert_eq!(config.max_sequence_length, cloned_config.max_sequence_length);
    }

    #[test]
    fn test_config_debug_format() {
        let config = TrainingConfig::default();
        let debug_str = format!("{:?}", config);
        
        // Should contain key information
        assert!(debug_str.contains("learning_rate"));
        assert!(debug_str.contains("batch_size"));
        assert!(debug_str.contains("epochs"));
        assert!(debug_str.contains("max_sequence_length"));
    }
}