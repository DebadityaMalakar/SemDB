# SemDB: Semantic Word Database

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![OpenMP Fixed](https://img.shields.io/badge/OpenMP-Workaround-green.svg)](https://www.intel.com/content/www/us/en/developer/articles/technical/openmp-thread-affinity-control.html)

A comprehensive semantic word database builder that uses state-of-the-art LLMs (Mistral-7B & Qwen-7B) to analyze words, extract rich semantic information, and create a searchable vector database. Perfect for NLP research, educational tools, and semantic analysis applications.

**Author**: [Debaditya Malakar](https://github.com/DebadityaMalakar)

## 🌟 Features

- **Multi-Model Analysis**: Leverages Mistral-7B and Qwen-7B for comprehensive word analysis
- **Rich Semantic Extraction**: Extracts definitions, POS tags, synonyms, antonyms, etymology, examples, and more
- **Vector Database**: ChromaDB integration for semantic similarity search
- **RESTful API**: FastAPI backend with Swagger documentation
- **Cross-Platform**: Works on Windows 10/11, Linux, macOS, and Google Colab
- **Batch Processing**: Efficient batch processing with progress tracking
- **Multiple Export Formats**: JSON and CSV exports with optional vector embeddings
- **Interactive & Automated Modes**: Both interactive and headless operation modes

## 📋 Prerequisites

- **Python 3.10+** (Tested on 3.10, 3.11, 3.12)
- **RAM**: 8GB minimum, 16GB recommended
- **Disk Space**: 15GB+ for model downloads
- **GPU (Optional)**: NVIDIA GPU with 8GB+ VRAM for accelerated processing
- **Internet Connection**: Required for initial model downloads

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/DebadityaMalakar/SemDB.git
cd SemDB
```

### 2. Set Environment Variable (CRITICAL FOR WINDOWS)

#### 🚨 Important: Prevent OpenMP Errors
Before running, set this environment variable to avoid OpenMP conflicts:

**Windows (Command Prompt):**
```bash
set KMP_DUPLICATE_LIB_OK=TRUE
```

**Windows (PowerShell):**
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

**Linux/macOS:**
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

**To set permanently on Windows:**
1. Press `Win + X` → System → Advanced system settings
2. Click "Environment Variables"
3. Under "User variables", click "New"
4. Variable: `KMP_DUPLICATE_LIB_OK`, Value: `TRUE`
5. Click OK and restart your terminal

### 3. Install Dependencies

#### Option A: Let the script auto-install (Recommended)
```bash
python src/main_native.py
```
The script will automatically detect and install missing packages.

#### Option B: Manual installation
```bash
pip install torch transformers accelerate chromadb sentence-transformers
pip install fastapi uvicorn pydantic nltk httpx
```

### 4. Install NLTK Data
```python
import nltk
nltk.download('words')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
```

## 🎯 Usage

### Starting SemDB

#### Option 1: Native Version (Recommended for Windows)
```bash
# Set environment variable first
set KMP_DUPLICATE_LIB_OK=TRUE

# Run the application
python src/main_native.py
```

#### Option 2: Interactive Version (Choose environment)
```bash
python src/main.py
```

### Default Server Information
- **API Server**: `http://127.0.0.1:8000`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`
- **Alternative Documentation**: `http://127.0.0.1:8000/redoc`

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API root with all endpoints |
| `/health` | GET | Health check and system status |
| `/status` | GET | Detailed system and GPU information |
| `/analyze` | POST | Analyze a single word |
| `/analyze/batch` | POST | Analyze multiple words (batch processing) |
| `/tasks/{task_id}` | GET | Check status of batch processing tasks |
| `/train` | POST | Start automated training on NLTK word list |
| `/train/status` | GET | Get training progress and statistics |
| `/word/{word}` | GET | Retrieve detailed information about a word |
| `/search` | POST | Semantic similarity search |
| `/database/stats` | GET | Get comprehensive database statistics |
| `/database/export` | POST | Export database in JSON or CSV format |

## 🔧 Example Usage

### Analyze a Single Word
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "word": "ephemeral",
    "context": "lasting for a very short time"
  }'
```

### Batch Process Words
```bash
curl -X POST "http://127.0.0.1:8000/analyze/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "words": ["serendipity", "ubiquitous", "eloquent", "resilient"],
    "batch_size": 4,
    "force_reprocess": false
  }'
```

### Semantic Search
```bash
curl -X POST "http://127.0.0.1:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "joy and happiness in difficult times",
    "limit": 10,
    "threshold": 0.6,
    "include_details": true
  }'
```

### Start Automated Training
```bash
curl -X POST "http://127.0.0.1:8000/train" \
  -H "Content-Type: application/json" \
  -d '{
    "max_words": 500,
    "batch_size": 10,
    "models": ["mistral", "qwen"],
    "priority_words": ["python", "machine", "learning", "semantic"]
  }'
```

## 🗂️ Project Structure

```
SemDB/
├── LICENSE              # Apache License 2.0
├── NOTICE.txt          # Attribution notices
├── src/
│   ├── main_native.py  # Windows-optimized version
│   ├── main.py         # Cross-platform interactive version
│   └── __init__.py
├── data/
│   ├── word_database.db   # SQLite database (auto-created)
│   ├── chroma_db/         # Vector database storage
│   ├── model_cache/       # Downloaded model files
│   └── exports/           # Export files
├── pyproject.toml       # Project configuration
├── README.md           # This file
└── .gitignore
```

## ⚙️ Configuration

### Environment Variables
```bash
# Authentication (optional)
set WORD_DB_API_KEY=your_custom_secret_key

# Performance tuning
set KMP_DUPLICATE_LIB_OK=TRUE    # REQUIRED for Windows
set FORCE_CPU=false              # Set to true to force CPU usage
set BATCH_SIZE=10                # Adjust based on available memory
```

### File Locations (Windows Default)
- **Models Cache**: `C:\Users\[YourUsername]\word_db_cache\models\`
- **Database**: `C:\Users\[YourUsername]\word_db_cache\word_database.db`
- **Vector Store**: `C:\Users\[YourUsername]\word_db_cache\chroma_db\`
- **Exports**: `C:\Users\[YourUsername]\word_db_cache\exports\`

## 🛠️ Troubleshooting

### Common Issues

#### 1. OpenMP DLL Conflict (Windows)
**Error:**
```
OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized.
```

**Solution:** Ensure you've set the environment variable:
```bash
set KMP_DUPLICATE_LIB_OK=TRUE
```

#### 2. CUDA Out of Memory
**Symptoms:** `CUDA out of memory` error

**Solutions:**
- Reduce batch size: Set `BATCH_SIZE = 5` in the script
- Force CPU usage: Set `FORCE_CPU = True`
- Clear GPU cache: `torch.cuda.empty_cache()`

#### 3. Model Download Issues
**Solutions:**
- Check internet connection
- Use VPN if in restricted region
- Clear cache folder and retry
- Manually download models from Hugging Face

#### 4. Port Already in Use
**Solution:** Change API port in configuration:
```python
API_PORT = 8001  # Change from 8000 to 8001
```

### Performance Optimization

| Scenario | Recommended Settings |
|----------|---------------------|
| **GPU with 8GB VRAM** | `BATCH_SIZE=10`, `USE_4BIT=True` |
| **GPU with 4GB VRAM** | `BATCH_SIZE=5`, `USE_4BIT=True` |
| **CPU-only** | `FORCE_CPU=True`, `BATCH_SIZE=5` |
| **Google Colab Free** | `BATCH_SIZE=8`, `MAX_WORDS=200` |

## 📈 Data Schema

Each word entry includes:
- **Basic Information**: Word, POS tag, complexity level, domain
- **Semantic Content**: Multiple definitions, usage examples, etymology
- **Relations**: Synonyms, antonyms, related words (8+ per word)
- **Metadata**: Source models, processing time, frequency
- **Vector Representation**: 384-dimensional embedding

## 📤 Export Options

### JSON Export (with vectors)
```bash
curl -X POST "http://127.0.0.1:8000/database/export" \
  -H "Content-Type: application/json" \
  -d '{
    "format": "json",
    "include_vectors": true
  }'
```

### CSV Export (tabular data)
```bash
curl -X POST "http://127.0.0.1:8000/database/export" \
  -H "Content-Type: application/json" \
  -d '{
    "format": "csv",
    "include_vectors": false
  }'
```

## 🔮 Future Enhancements

Planned features:
- [ ] Support for more LLM models (Llama 3, Phi-3)
- [ ] Web-based UI dashboard
- [ ] Real-time collaborative editing
- [ ] Advanced analytics and visualization
- [ ] Plugin system for custom analyzers
- [ ] Docker container support

## 🤝 Contributing

Contributions are welcome! Here's how:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

### Development Setup
```bash
# Clone and setup
git clone https://github.com/DebadityaMalakar/SemDB.git
cd SemDB

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install development dependencies
pip install -e .[dev]
```

## 📄 License

Copyright 2025 Debaditya Malakar

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the [LICENSE](LICENSE) file for the full text.

## 🙏 Acknowledgments

- [Mistral AI](https://mistral.ai/) for the excellent Mistral-7B model
- [Qwen Team](https://qwenlm.github.io/) for Qwen-7B model
- [Hugging Face](https://huggingface.co/) for model hosting and transformers library
- [ChromaDB](https://www.trychroma.com/) for the vector database
- [Sentence Transformers](https://www.sbert.net/) for embedding models
- [Apache Software Foundation](https://www.apache.org/) for the Apache 2.0 license

## 📞 Support

For issues, questions, or suggestions:

1. **Check Troubleshooting Section** above
2. **Open an Issue** on [GitHub](https://github.com/DebadityaMalakar/SemDB/issues)
3. **Ensure** you've set `KMP_DUPLICATE_LIB_OK=TRUE` (Windows users)

---

**Note**: First run downloads ~15GB of model files. Ensure you have sufficient disk space and a stable internet connection. Processing 1000 words typically takes 2-4 hours depending on hardware.

**Happy Analyzing!** 🚀

## 🔗 Links

- [GitHub Repository](https://github.com/DebadityaMalakar/SemDB)
- [Issue Tracker](https://github.com/DebadityaMalakar/SemDB/issues)
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

---

*SemDB - Building semantic understanding, one word at a time.*