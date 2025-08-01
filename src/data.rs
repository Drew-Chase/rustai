use walkdir::WalkDir;
use std::fs;
use std::path::Path;
use log::{debug, warn, info};
use anyhow::{Result, Context};

/// Collect all UTF-8 readable files from the given directory
pub fn collect_text_files(data_dir: &str) -> Result<Vec<String>> {
    info!("Starting file collection from directory: {}", data_dir);
    
    let mut text_files = Vec::new();
    let mut total_files = 0;
    let mut skipped_files = 0;

    for entry in WalkDir::new(data_dir) {
        let entry = entry.context("Failed to read directory entry")?;
        
        if entry.path().is_file() {
            total_files += 1;
            let path = entry.path();
            debug!("Processing file: {}", path.display());
            
            match read_utf8_file(path) {
                Ok(content) => {
                    debug!("Successfully read file: {} ({} bytes)", path.display(), content.len());
                    text_files.push(content);
                }
                Err(e) => {
                    warn!("Skipping file '{}': {}", path.display(), e);
                    skipped_files += 1;
                }
            }
        }
    }

    info!("File collection completed: {} files processed, {} UTF-8 files collected, {} files skipped", 
          total_files, text_files.len(), skipped_files);
    
    Ok(text_files)
}

fn read_utf8_file(path: &Path) -> Result<String> {
    fs::read_to_string(path)
        .with_context(|| format!("Failed to read file as UTF-8: {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    use std::fs;

    #[test]
    fn test_collect_text_files_empty_directory() {
        let temp_dir = TempDir::new().unwrap();
        let result = collect_text_files(temp_dir.path().to_str().unwrap()).unwrap();
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_collect_text_files_with_utf8_files() {
        let temp_dir = TempDir::new().unwrap();
        let temp_path = temp_dir.path();

        // Create test files
        fs::write(temp_path.join("test1.txt"), "Hello, world!").unwrap();
        fs::write(temp_path.join("test2.rs"), "fn main() { println!(\"Hello\"); }").unwrap();
        fs::write(temp_path.join("test3.md"), "# Test Markdown\n\nThis is a test.").unwrap();

        let result = collect_text_files(temp_path.to_str().unwrap()).unwrap();
        assert_eq!(result.len(), 3);
        assert!(result.contains(&"Hello, world!".to_string()));
        assert!(result.contains(&"fn main() { println!(\"Hello\"); }".to_string()));
        assert!(result.contains(&"# Test Markdown\n\nThis is a test.".to_string()));
    }

    #[test]
    fn test_collect_text_files_with_subdirectories() {
        let temp_dir = TempDir::new().unwrap();
        let temp_path = temp_dir.path();

        // Create subdirectory structure
        let sub_dir = temp_path.join("subdir");
        fs::create_dir(&sub_dir).unwrap();

        // Create files in root and subdirectory
        fs::write(temp_path.join("root.txt"), "Root file").unwrap();
        fs::write(sub_dir.join("sub.txt"), "Sub file").unwrap();

        let result = collect_text_files(temp_path.to_str().unwrap()).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.contains(&"Root file".to_string()));
        assert!(result.contains(&"Sub file".to_string()));
    }

    #[test]
    fn test_collect_text_files_with_binary_files() {
        let temp_dir = TempDir::new().unwrap();
        let temp_path = temp_dir.path();

        // Create a valid UTF-8 file
        fs::write(temp_path.join("valid.txt"), "Valid UTF-8 content").unwrap();
        
        // Create a binary file (invalid UTF-8)
        fs::write(temp_path.join("binary.bin"), &[0xFF, 0xFE, 0x00, 0x01]).unwrap();

        let result = collect_text_files(temp_path.to_str().unwrap()).unwrap();
        // Should only collect the valid UTF-8 file
        assert_eq!(result.len(), 1);
        assert!(result.contains(&"Valid UTF-8 content".to_string()));
    }

    #[test]
    fn test_collect_text_files_nonexistent_directory() {
        let result = collect_text_files("/nonexistent/directory/path");
        assert!(result.is_err());
    }

    #[test]
    fn test_read_utf8_file_valid() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("test.txt");
        let content = "Test content with UTF-8: 🚀 🦀";
        fs::write(&file_path, content).unwrap();

        let result = read_utf8_file(&file_path).unwrap();
        assert_eq!(result, content);
    }

    #[test]
    fn test_read_utf8_file_nonexistent() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("nonexistent.txt");
        
        let result = read_utf8_file(&file_path);
        assert!(result.is_err());
    }

    #[test]
    fn test_collect_text_files_mixed_content() {
        let temp_dir = TempDir::new().unwrap();
        let temp_path = temp_dir.path();

        // Create files with different content types
        fs::write(temp_path.join("empty.txt"), "").unwrap();
        fs::write(temp_path.join("unicode.txt"), "Unicode: 🌟 ñáéíóú 中文").unwrap();
        fs::write(temp_path.join("code.py"), "print('Hello, Python!')").unwrap();
        fs::write(temp_path.join("json.json"), r#"{"key": "value"}"#).unwrap();

        let result = collect_text_files(temp_path.to_str().unwrap()).unwrap();
        assert_eq!(result.len(), 4);
        
        // Check that all files were collected
        assert!(result.contains(&"".to_string())); // empty file
        assert!(result.contains(&"Unicode: 🌟 ñáéíóú 中文".to_string()));
        assert!(result.contains(&"print('Hello, Python!')".to_string()));
        assert!(result.contains(&r#"{"key": "value"}"#.to_string()));
    }
}