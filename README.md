# 🚀 rustai CLI Trainer

A self-contained CLI tool in Rust that fine-tunes language models using your own data without Python dependencies.

## ✨ Features

- **Universal Text Input**: Accepts any directory of UTF-8 text files (code, documentation, markdown, plain text, etc.)
- **Hugging Face Integration**: Uses any Hugging Face model ID as the base model
- **Rust-Native**: Fine-tunes models using Rust-native tooling (future: llama-rs or candle)
- **Lightweight Output**: Produces specialized, lightweight models tailored to your training data

## 🏗️ Project Structure

```
rustai/
├── src/
│   ├── main.rs         # CLI entrypoint
│   ├── data.rs         # Walks data directory and collects all text files
│   ├── tokenize.rs     # Loads tokenizer and encodes all content
│   ├── train.rs        # Trains the model via llama-rs or candle
│   └── config.rs       # Future: configurable training parameters
├── models/             # Local cache for model/tokenizer artifacts
├── output/             # Fine-tuned model artifacts
├── Cargo.toml
└── README.md
```

## 🚀 Usage

### Basic Command

```bash
rustai --data-path ./training_corpus --base-model deepseek-ai/deepseek-coder-1.3b-base --output-model ./output/rustai-specialist.gguf
```

### Arguments

- `--data-path`: Path to the directory containing training data (UTF-8 text files)
- `--base-model`: Hugging Face model ID to use as base model
- `--output-model`: Output path for the fine-tuned model

### Example

```bash
# Fine-tune a coding model with your project files
rustai --data-path ./my_project --base-model microsoft/DialoGPT-medium --output-model ./output/my-specialized-model.gguf
```

## 📋 Prerequisites

1. **Rust**: Install from [rustup.rs](https://rustup.rs/)
2. **Hugging Face Account** (optional): Required only for gated/private models
   - Create account at [huggingface.co](https://huggingface.co)
   - Generate access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - Accept model terms if accessing gated models (e.g., Llama-2)

## 🔧 Installation

### From Source

```bash
git clone <repository-url>
cd rustai
cargo build --release
```

The binary will be available at `target/release/rustai`.

## 📁 Data Preparation

The tool automatically:
- Walks through the specified data directory recursively
- Filters for files that can be read as UTF-8
- Skips binary files and non-text content
- Collects all valid text content for training

Supported file types include:
- Source code files (`.rs`, `.py`, `.js`, `.cpp`, etc.)
- Documentation (`.md`, `.txt`, `.rst`)
- Configuration files (`.toml`, `.yaml`, `.json`)
- Any UTF-8 encoded text file

## 🔐 Authentication

The CLI automatically detects when models require authentication and guides you through the process:

### Public Models
- Most models work without authentication
- Downloads proceed automatically

### Gated/Private Models
- CLI detects authentication requirements (HTTP 401/403 errors)
- Interactive prompt appears with clear instructions:
  ```
  🔐 Authentication Required
  The model 'meta-llama/Llama-2-7b-hf' requires authentication to access.
  You need a Hugging Face account and access token.
  
  To get your token:
  1. Go to https://huggingface.co/settings/tokens
  2. Create a new token or copy an existing one
  3. Make sure you have access to the model (accept terms if needed)
  
  Do you want to provide your Hugging Face token to download this model? [y/N]
  ```
- Token input is hidden for security
- Authentication is used only for the current session

### Supported Authentication Scenarios
- ✅ Gated models (e.g., Llama-2, CodeLlama)
- ✅ Private organization models
- ✅ Models requiring terms acceptance
- ✅ Automatic fallback for public models

## 🧠 Training Process

1. **Data Collection**: Recursively scans the data directory for UTF-8 text files with comprehensive logging
2. **Authentication Check**: Automatically detects and handles model access requirements
3. **Tokenization**: Uses the specified model's tokenizer to encode all text content
4. **Model Initialization**: Creates transformer model with LoRA adapters using candle framework
5. **Dataset Splitting**: Automatically splits data into training and validation sets
6. **Training Loop**: Fine-tunes the model using AdamW optimizer with real-time progress tracking
7. **Validation**: Evaluates model performance on validation set after each epoch
8. **Model Export**: Saves the trained model with metadata compatible with Ollama and AI Studio

## ✅ Implemented Features

- [x] **Real Training Backend**: Integration with candle for actual fine-tuning with transformer architectures
- [x] **Better File Detection**: Enhanced filtering for non-UTF8 files with comprehensive logging
- [x] **Configuration Files**: Training config from CLI arguments or TOML files with validation
- [x] **Model Downloader**: Automatic model and tokenizer downloading from Hugging Face with authentication
- [x] **LoRA Support**: LoRA-based adapter training to reduce memory usage and improve efficiency
- [x] **Progress Tracking**: Real-time training progress and metrics with visual progress bars
- [x] **Validation Split**: Automatic train/validation data splitting with configurable ratios

## 🔮 Future Improvements

- [ ] **Prompt Templating**: Support for instruction format and prompt templates
- [ ] **GGUF Export**: Direct GGUF format export (currently exports safetensors + metadata)
- [ ] **GPU Optimization**: Enhanced GPU memory management and multi-GPU support
- [ ] **Model Quantization**: Post-training quantization for smaller model sizes
- [ ] **Advanced LoRA**: Support for QLoRA and other parameter-efficient fine-tuning methods

## 🛠️ Development

### Building

```bash
cargo build
```

### Running Tests

```bash
cargo test
```

### Development Mode

```bash
cargo run -- --data-path ./example_data --base-model test-model --output-model ./output/test.gguf
```

## 📝 Current Status

This is a **fully functional** implementation with:
- ✅ Complete CLI interface with comprehensive argument parsing
- ✅ Data collection and UTF-8 file processing with enhanced logging
- ✅ Tokenization using Hugging Face tokenizers with authentication support
- ✅ **Real training backend** using candle framework with transformer architectures
- ✅ **LoRA fine-tuning** for memory-efficient parameter updates
- ✅ **Progress tracking** with real-time metrics and visual progress bars
- ✅ **Validation splitting** and model evaluation
- ✅ **Model export** with metadata compatible with Ollama and AI Studio

The implementation provides production-ready fine-tuning capabilities using Rust-native ML libraries (candle) for actual transformer model training.

## 🤝 Contributing

Contributions are welcome! Areas of particular interest:
- Direct GGUF format export implementation
- Advanced LoRA techniques (QLoRA, AdaLoRA)
- GPU memory optimization and multi-GPU support
- Model quantization and compression techniques
- Enhanced data preprocessing and prompt templating
- Performance optimizations and benchmarking

## 📄 License

[Add your license information here]

---

**Note**: This tool is designed to be a foundation for Rust-native ML training. The current version focuses on data processing and CLI interface, with training backend integration planned for future releases.