"""
Comprehensive Word Vector Database Builder for Windows 10
Uses Mistral and Qwen LLMs with strict authoritative instructions
Processes words in batches with FastAPI endpoint
FIXED: Dependency issues and parallel training
"""

import json
import hashlib
import time
import random
import gc
import os
import subprocess
import sys
import importlib
from typing import List, Dict, Set, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import sqlite3
from datetime import datetime
import numpy as np
from enum import Enum
import warnings
import threading
import queue
warnings.filterwarnings('ignore')

# ============ PACKAGE INSTALLATION FOR WINDOWS ============
def detect_and_install_packages():
    """Install packages using pip on Windows with correct versions"""
    
    def install_with_pip(package: str):
        """Install package using pip"""
        try:
            print(f"  Installing: {package}")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", package],
                check=True,
                capture_output=True,
                text=True
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"  ✗ pip install failed: {e.stderr}")
            return False
    
    # Required packages with compatible versions
    required_packages = [
        "torch",
        "transformers",
        "accelerate",
        "chromadb",
        "sentence-transformers",
        "pydantic==2.10.5",  # Compatible version
        "fastapi==0.115.6",  # Compatible version
        "uvicorn[standard]",
        "nltk",
        "scipy",
        "python-multipart",
        "httpx"
    ]
    
    print("Checking and installing required packages...")
    
    # First uninstall problematic versions
    print("\nEnsuring compatible versions...")
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "fastapi", "pydantic"],
        capture_output=True,
        text=True
    )
    
    for package in required_packages:
        package_name = package.split('[')[0].split('==')[0].split(' ')[0]
        try:
            if '==' not in package:  # Only check if no version specified
                importlib.import_module(package_name.replace('-', '_'))
                print(f"✓ {package_name} already installed")
            else:
                install_with_pip(package)
        except ImportError:
            install_with_pip(package)
    
    # Install NLTK data
    try:
        import nltk
        print("\nDownloading NLTK data...")
        nltk_data = ['words', 'punkt', 'averaged_perceptron_tagger', 'wordnet']
        for data in nltk_data:
            try:
                nltk.data.find(f'tokenizers/{data}' if data == 'punkt' else f'corpora/{data}')
                print(f"✓ NLTK {data} already downloaded")
            except LookupError:
                print(f"  Downloading NLTK {data}...")
                nltk.download(data, quiet=True)
                print(f"  ✓ NLTK {data} downloaded")
    except Exception as e:
        print(f"✗ NLTK setup failed: {e}")

# Run installation
detect_and_install_packages()

# Now import everything
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Depends, status
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import uvicorn
from contextlib import asynccontextmanager
import httpx
from typing import Generator
import asyncio

# ============ WINDOWS-SPECIFIC CONFIGURATION ============
class ModelType(Enum):
    MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"
    QWEN = "Qwen/Qwen3-4B-Instruct-2507"
    LLAMA = "meta-llama/Llama-2-7b-chat-hf"

# Windows-compatible paths
USER_HOME = Path.home()
CACHE_DIR = USER_HOME / "word_db_cache" / "models"
DB_PATH = USER_HOME / "word_db_cache" / "word_database.db"
CHROMA_PATH = USER_HOME / "word_db_cache" / "chroma_db"
EXPORT_DIR = USER_HOME / "word_db_cache" / "exports"

# Settings
BATCH_SIZE = 10
MAX_WORDS = 100
USE_4BIT = False  # Disabled for Windows compatibility
FORCE_CPU = False
API_HOST = "127.0.0.1"  # localhost for Windows
API_PORT = 8000
API_KEY = os.environ.get("WORD_DB_API_KEY", "secret_key_123")

# Create directories
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# ============ DATA MODELS ============
class WordRequest(BaseModel):
    word: str = Field(..., description="Word to analyze", min_length=1, max_length=50)
    context: Optional[str] = Field(None, description="Optional context for the word", max_length=500)
    
    @field_validator('word')
    @classmethod
    def validate_word(cls, v):
        if not v.isalpha():
            raise ValueError('Word must contain only letters')
        return v.lower()

class BatchRequest(BaseModel):
    words: List[str] = Field(..., description="List of words to process")
    batch_size: Optional[int] = Field(BATCH_SIZE, ge=1, le=50, description="Batch size for processing")
    force_reprocess: Optional[bool] = Field(False, description="Reprocess even if word exists")

class TrainingConfig(BaseModel):
    max_words: Optional[int] = Field(MAX_WORDS, ge=1, le=1000, description="Maximum words to process")
    batch_size: Optional[int] = Field(BATCH_SIZE, ge=1, le=50, description="Batch size")
    force_cpu: Optional[bool] = Field(FORCE_CPU, description="Force CPU usage")
    models: Optional[List[str]] = Field(["mistral", "qwen"], description="Models to use for analysis")
    priority_words: Optional[List[str]] = Field([], description="Words to process first")

class SearchQuery(BaseModel):
    query: str = Field(..., description="Search query")
    limit: Optional[int] = Field(10, ge=1, le=100, description="Number of results")
    threshold: Optional[float] = Field(0.5, ge=0.0, le=1.0, description="Similarity threshold")
    include_details: Optional[bool] = Field(True, description="Include full word details")

class ExportConfig(BaseModel):
    format: str = Field("json", description="Export format (json, csv)")
    include_vectors: Optional[bool] = Field(False, description="Include vector embeddings")

class TrainingStatus(BaseModel):
    is_training: bool = False
    current_batch: int = 0
    total_batches: int = 0
    words_processed: int = 0
    total_words: int = 0
    success_rate: float = 0.0
    elapsed_time: float = 0.0
    estimated_time_remaining: float = 0.0
    current_word: Optional[str] = None
    memory_usage: Optional[Dict[str, float]] = None

class SystemStatus(BaseModel):
    gpu_available: bool
    gpu_name: Optional[str]
    gpu_memory: Optional[float]
    system_memory: Optional[float]
    disk_usage: Dict[str, float]
    python_version: str
    torch_version: str

# ============ DATA STRUCTURES ============
@dataclass
class WordNode:
    name: str
    tags: Set[str]
    related_words: Set[str]
    examples: List[str]
    vector_hash: str
    model_sources: Dict[str, Dict[str, Any]]
    definitions: Optional[List[str]] = None
    pos: Optional[str] = None
    frequency: Optional[float] = None
    complexity: Optional[str] = None
    domain: Optional[str] = None
    etymology: Optional[str] = None
    synonyms: Optional[Set[str]] = None
    antonyms: Optional[Set[str]] = None
    pronunciation: Optional[str] = None

    def to_dict(self):
        return {
            "name": self.name,
            "tags": sorted(list(self.tags)),
            "related_words": sorted(list(self.related_words)),
            "examples": self.examples,
            "vector_hash": self.vector_hash,
            "model_sources": self.model_sources,
            "definitions": self.definitions or [],
            "pos": self.pos,
            "frequency": self.frequency,
            "complexity": self.complexity,
            "domain": self.domain,
            "etymology": self.etymology,
            "synonyms": sorted(list(self.synonyms)) if self.synonyms else [],
            "antonyms": sorted(list(self.antonyms)) if self.antonyms else [],
            "pronunciation": self.pronunciation,
            "timestamp": datetime.now().isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict):
        return cls(
            name=data["name"],
            tags=set(data["tags"]),
            related_words=set(data["related_words"]),
            examples=data["examples"],
            vector_hash=data["vector_hash"],
            model_sources=data["model_sources"],
            definitions=data.get("definitions"),
            pos=data.get("pos"),
            frequency=data.get("frequency"),
            complexity=data.get("complexity"),
            domain=data.get("domain"),
            etymology=data.get("etymology"),
            synonyms=set(data.get("synonyms", [])),
            antonyms=set(data.get("antonyms", [])),
            pronunciation=data.get("pronunciation")
        )

# ============ PARALLEL TRAINING MANAGER ============
class ParallelTrainingManager:
    """Manages training in a separate thread"""
    
    def __init__(self):
        self.training_thread = None
        self.stop_flag = threading.Event()
        self.status_queue = queue.Queue()
        self.training_active = False
        
    def start_training(self, processor, config):
        """Start training in a separate thread"""
        if self.training_active:
            return False
            
        self.stop_flag.clear()
        self.training_thread = threading.Thread(
            target=self._training_worker,
            args=(processor, config),
            daemon=True
        )
        self.training_thread.start()
        self.training_active = True
        return True
    
    def stop_training(self):
        """Stop training"""
        self.stop_flag.set()
        if self.training_thread:
            self.training_thread.join(timeout=5)
        self.training_active = False
    
    def _training_worker(self, processor, config):
        """Training worker function - runs in separate thread"""
        try:
            import nltk
            from nltk.corpus import words as nltk_words
            
            # Get words
            try:
                nltk.data.find('corpora/words')
            except LookupError:
                nltk.download('words', quiet=True)
            
            all_words = list(set(w.lower() for w in nltk_words.words() 
                               if w.isalpha() and 3 <= len(w) <= 20))
            all_words = config.priority_words + [w for w in all_words 
                                                 if w not in config.priority_words]
            all_words = all_words[:config.max_words]
            
            total_batches = (len(all_words) + config.batch_size - 1) // config.batch_size
            
            print(f"\n[TRAINING] Started: {len(all_words)} words, {total_batches} batches")
            
            # Update status
            self.status_queue.put({
                'total_words': len(all_words),
                'total_batches': total_batches,
                'words_processed': 0,
                'current_batch': 0
            })
            
            batch_num = 1
            words_processed = 0
            
            while not self.stop_flag.is_set() and words_processed < len(all_words):
                start_idx = (batch_num - 1) * config.batch_size
                end_idx = start_idx + config.batch_size
                batch_words = all_words[start_idx:end_idx]
                
                if not batch_words:
                    break
                
                print(f"[TRAINING] Batch {batch_num}/{total_batches}: {len(batch_words)} words")
                
                batch_start = time.time()
                successful = 0
                
                for word in batch_words:
                    if self.stop_flag.is_set():
                        break
                        
                    try:
                        # Process word synchronously in training thread
                        result = processor.process_single_word_sync(word, models=config.models)
                        successful += 1
                    except Exception as e:
                        print(f"  [TRAINING] Error processing {word}: {e}")
                    
                    words_processed += 1
                    
                    # Update status
                    self.status_queue.put({
                        'words_processed': words_processed,
                        'current_batch': batch_num,
                        'current_word': word,
                        'success_rate': (successful / len(batch_words)) * 100
                    })
                
                batch_time = time.time() - batch_start
                
                # Log batch
                cursor = processor.connection.cursor()
                cursor.execute('''
                    INSERT INTO batch_logs
                    (batch_number, words_processed, successful, failed,
                     start_time, end_time, total_time, avg_time_per_word)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    batch_num,
                    len(batch_words),
                    successful,
                    len(batch_words) - successful,
                    datetime.fromtimestamp(batch_start).isoformat(),
                    datetime.fromtimestamp(time.time()).isoformat(),
                    batch_time,
                    batch_time / len(batch_words) if batch_words else 0
                ))
                processor.connection.commit()
                
                print(f"  [TRAINING] Completed: {successful}/{len(batch_words)} successful")
                
                batch_num += 1
            
            print("\n[TRAINING] Completed!")
            self.status_queue.put({'training_complete': True})
            
        except Exception as e:
            print(f"[TRAINING] Error: {e}")
            self.status_queue.put({'error': str(e)})
        finally:
            self.training_active = False

# ============ ENHANCED LLM MANAGER ============
class EnhancedLLMManager:
    def __init__(self):
        self.current_model = None
        self.models = {}
        self.tokenizers = {}
        self.pipelines = {}
        self.model_versions = {
            "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
            "qwen": "Qwen/Qwen2.5-7B-Instruct",
            "llama": "meta-llama/Llama-2-7b-chat-hf"
        }
        self.model_configs = {
            "mistral": {
                "max_length": 4096,
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.2
            },
            "qwen": {
                "max_length": 32768,
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.2
            },
            "llama": {
                "max_length": 4096,
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.2
            }
        }
        self.lock = threading.Lock()  # Thread safety

    def _force_gc(self):
        """Force garbage collection"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        time.sleep(0.1)

    def get_model_name(self, model_type: str) -> str:
        """Get model name from type"""
        return self.model_versions.get(model_type, self.model_versions["mistral"])

    def load_model(self, model_type: str) -> Any:
        """Load model with Windows compatibility - thread safe"""
        with self.lock:
            model_name = self.get_model_name(model_type)
            
            if model_name in self.pipelines:
                self.current_model = model_type
                return self.pipelines[model_name]

            print(f"╔{'═'*60}╗")
            print(f"║ LOADING {model_type.upper():^58} ║")
            print(f"╚{'═'*60}╝")

            self._force_gc()

            try:
                # Load tokenizer
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    cache_dir=str(CACHE_DIR),
                    trust_remote_code=True,
                    padding_side="left"
                )

                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                # Windows-compatible model loading
                load_kwargs = {
                    "cache_dir": str(CACHE_DIR),
                    "trust_remote_code": True,
                    "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                }

                if not FORCE_CPU and torch.cuda.is_available():
                    load_kwargs["device_map"] = "auto"
                    load_kwargs["low_cpu_mem_usage"] = True
                    print("  Using GPU")
                else:
                    load_kwargs["device_map"] = {"": "cpu"}
                    print("  Using CPU")

                print(f"  Downloading model...")
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **load_kwargs
                )

                model.config.pad_token_id = tokenizer.pad_token_id
                model.eval()

                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    max_new_tokens=512,
                    temperature=self.model_configs[model_type]["temperature"],
                    top_p=self.model_configs[model_type]["top_p"],
                    do_sample=True,
                    repetition_penalty=self.model_configs[model_type]["repetition_penalty"],
                    truncation=True,
                    batch_size=1
                )

                self.models[model_name] = model
                self.tokenizers[model_name] = tokenizer
                self.pipelines[model_name] = pipe
                self.current_model = model_type

                print(f"✓ {model_type.capitalize()} loaded successfully")

                return pipe

            except Exception as e:
                print(f"✗ Failed to load {model_type}: {e}")
                self._force_gc()
                raise

    def unload_model(self, model_type: str):
        """Unload specific model - thread safe"""
        with self.lock:
            model_name = self.get_model_name(model_type)
            if model_name in self.models:
                print(f"Unloading {model_type}...")
                del self.models[model_name]
                del self.tokenizers[model_name]
                del self.pipelines[model_name]
                
                if self.current_model == model_type:
                    self.current_model = None
                
                self._force_gc()

    def analyze_with_model(self, model_type: str, prompt: str) -> Dict[str, Any]:
        """Analyze with specific model"""
        pipe = self.load_model(model_type)
        
        try:
            messages = [
                {"role": "system", "content": self._get_enhanced_instruction()},
                {"role": "user", "content": prompt}
            ]

            config = self.model_configs[model_type]
            
            result = pipe(
                messages,
                max_new_tokens=400,
                temperature=config["temperature"],
                top_p=config["top_p"],
                do_sample=True,
                repetition_penalty=config["repetition_penalty"],
                truncation=True,
                pad_token_id=pipe.tokenizer.pad_token_id,
                eos_token_id=pipe.tokenizer.eos_token_id,
                num_return_sequences=1
            )

            response = result[0]['generated_text']
            
            if isinstance(response, list):
                for msg in reversed(response):
                    if isinstance(msg, dict) and msg.get('role') == 'assistant':
                        response = msg.get('content', '')
                        break
                else:
                    response = ' '.join(str(msg.get('content', '')) for msg in response if isinstance(msg, dict))

            return {"response": str(response).strip(), "model": model_type}

        except Exception as e:
            return {"error": str(e), "model": model_type}

    def _get_enhanced_instruction(self) -> str:
        """Get enhanced instruction for LLMs"""
        return """**COMPREHENSIVE WORD ANALYSIS PROTOCOL**

**CRITICAL REQUIREMENTS:**
1. Output MUST be valid JSON ONLY - no markdown, no explanations
2. Include ALL requested fields EXACTLY as specified
3. DO NOT hallucinate or invent information
4. Be precise, accurate, and comprehensive
5. If uncertain about any field, use empty arrays/strings

**OUTPUT FORMAT:**
{
    "word": "string",
    "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
    "related_words": ["word1", "word2", "word3", "word4", "word5", "word6", "word7", "word8"],
    "examples": ["example1", "example2", "example3"],
    "definitions": ["definition1", "definition2"],
    "pos": "noun/verb/adjective/adverb",
    "complexity": "simple/medium/complex",
    "domain": "general/technical/medical/scientific/literary/other",
    "etymology": "brief etymology if known",
    "synonyms": ["syn1", "syn2", "syn3"],
    "antonyms": ["ant1", "ant2"],
    "pronunciation": "IPA or simple pronunciation guide"
}"""

    def create_analysis_prompt(self, word: str, context: str = "") -> str:
        """Create analysis prompt"""
        prompt = f"""Analyze the word "{word}" comprehensively.
{('Context: ' + context) if context else 'Word stands alone.'}

Provide a detailed analysis with all required fields."""

        return f"{self._get_enhanced_instruction()}\n\n{prompt}"

# ============ BATCH PROCESSOR (continued in next part due to length) ============
class EnhancedBatchProcessor:
    def __init__(self):
        self.llm_manager = EnhancedLLMManager()
        self.vector_db = None
        self.connection = None
        self.embedder = None
        self.processed_words = set()
        self.word_cache = {}
        self.stats = {
            "total_words": 0,
            "successful": 0,
            "failed": 0,
            "total_time": 0.0,
            "avg_time_per_word": 0.0
        }
        self.db_lock = threading.Lock()  # Thread safety for database

    def initialize(self, reset: bool = False):
        """Initialize all components"""
        print("Initializing word database system...")

        self.vector_db = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=reset
            )
        )

        self.collection = self.vector_db.get_or_create_collection(
            name="enhanced_word_database",
            metadata={
                "hnsw:space": "cosine",
                "description": "Enhanced word vector database",
                "created": datetime.now().isoformat()
            }
        )

        self.connection = sqlite3.connect(
            str(DB_PATH), 
            check_same_thread=False  # Allow multi-threading
        )
        self.connection.row_factory = sqlite3.Row
        self._init_database()

        self.embedder = SentenceTransformer(
            'all-MiniLM-L6-v2',
            device='cuda' if torch.cuda.is_available() and not FORCE_CPU else 'cpu'
        )

        self._load_cache()

        print("✓ Systems initialized")
        return self

    def _init_database(self):
        """Initialize database schema"""
        cursor = self.connection.cursor()

        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS words (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word TEXT UNIQUE NOT NULL,
                vector_hash TEXT UNIQUE NOT NULL,
                pos TEXT,
                complexity TEXT,
                domain TEXT,
                frequency REAL DEFAULT 0,
                etymology TEXT,
                pronunciation TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                batch_number INTEGER,
                processing_time REAL,
                source_models TEXT
            )
        ''')

        cursor.execute('CREATE INDEX IF NOT EXISTS idx_word ON words(word)')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word_id INTEGER,
                tag TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (word_id) REFERENCES words (id) ON DELETE CASCADE,
                UNIQUE(word_id, tag, source_model)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS related_words (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_word_id INTEGER,
                target_word TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (source_word_id) REFERENCES words (id) ON DELETE CASCADE,
                UNIQUE(source_word_id, target_word, source_model)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word_id INTEGER,
                example TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (word_id) REFERENCES words (id) ON DELETE CASCADE
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS definitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word_id INTEGER,
                definition TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (word_id) REFERENCES words (id) ON DELETE CASCADE
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS synonyms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word_id INTEGER,
                synonym TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (word_id) REFERENCES words (id) ON DELETE CASCADE,
                UNIQUE(word_id, synonym)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS antonyms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word_id INTEGER,
                antonym TEXT NOT NULL,
                source_model TEXT,
                FOREIGN KEY (word_id) REFERENCES words (id) ON DELETE CASCADE,
                UNIQUE(word_id, antonym)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS batch_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_number INTEGER NOT NULL,
                words_processed INTEGER NOT NULL,
                successful INTEGER NOT NULL,
                failed INTEGER NOT NULL,
                start_time TIMESTAMP NOT NULL,
                end_time TIMESTAMP NOT NULL,
                total_time REAL NOT NULL,
                avg_time_per_word REAL NOT NULL
            )
        ''')

        self.connection.commit()

    def _load_cache(self):
        """Load word cache"""
        cursor = self.connection.cursor()
        cursor.execute("SELECT word, vector_hash FROM words")
        rows = cursor.fetchall()
        self.processed_words = {row['word'] for row in rows}
        self.word_cache = {row['word']: row['vector_hash'] for row in rows}
        
        print(f"✓ Loaded {len(self.processed_words)} words from cache")

    def is_word_processed(self, word: str) -> bool:
        """Check if word is processed"""
        return word in self.processed_words

    def process_single_word_sync(self, word: str, context: str = "", 
                                 models: List[str] = None, force: bool = False) -> Dict[str, Any]:
        """Process single word synchronously - for training thread"""
        if not force and self.is_word_processed(word):
            return self.get_word_details_sync(word)

        models = models or ["mistral", "qwen"]
        
        analyses = {}
        for model_type in models:
            try:
                prompt = self.llm_manager.create_analysis_prompt(word, context)
                result = self.llm_manager.analyze_with_model(model_type, prompt)
                analyses[model_type] = result
                
                self.llm_manager.unload_model(model_type)
                
            except Exception as e:
                analyses[model_type] = {"error": str(e)}
        
        word_node = self._combine_analyses(word, analyses)
        self._save_word_sync(word_node)
        
        return word_node.to_dict()

    async def process_single_word(self, word: str, context: str = "", 
                                  models: List[str] = None, force: bool = False) -> Dict[str, Any]:
        """Process single word asynchronously - for API requests"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            self.process_single_word_sync, 
            word, context, models, force
        )

    # ============ CONTINUATION OF EnhancedBatchProcessor ============

    def _combine_analyses(self, word: str, analyses: Dict[str, Dict]) -> WordNode:
        """Combine analyses from models"""
        all_tags = set()
        all_related = set()
        all_examples = []
        all_definitions = []
        all_synonyms = set()
        all_antonyms = set()
        model_details = {}
        
        for model_name, analysis in analyses.items():
            if "response" in analysis:
                try:
                    data = json.loads(analysis["response"])
                    
                    all_tags.update(data.get("tags", []))
                    all_related.update(data.get("related_words", []))
                    all_synonyms.update(data.get("synonyms", []))
                    all_antonyms.update(data.get("antonyms", []))
                    
                    for example in data.get("examples", []):
                        if example not in all_examples:
                            all_examples.append(example)
                    
                    for definition in data.get("definitions", []):
                        if definition not in all_definitions:
                            all_definitions.append(definition)
                    
                    model_details[model_name] = {
                        "tags": data.get("tags", []),
                        "related_words": data.get("related_words", []),
                        "parse_success": True
                    }
                    
                except json.JSONDecodeError:
                    model_details[model_name] = {"parse_success": False, "error": "Invalid JSON"}
            else:
                model_details[model_name] = {"parse_success": False, "error": analysis.get("error", "Unknown error")}
        
        context_text = f"{' '.join(all_definitions)} {' '.join(all_tags)}"
        vector_hash = hashlib.sha256(f"{word}_{context_text}".encode()).hexdigest()
        
        first_success = next((json.loads(a["response"]) for a in analyses.values() 
                             if "response" in a), None)
        
        return WordNode(
            name=word,
            tags=all_tags,
            related_words=all_related,
            examples=all_examples[:5],
            vector_hash=vector_hash,
            model_sources=model_details,
            definitions=all_definitions[:3],
            pos=first_success.get("pos") if first_success else "",
            complexity=first_success.get("complexity", "medium") if first_success else "medium",
            domain=first_success.get("domain", "general") if first_success else "general",
            etymology=first_success.get("etymology") if first_success else None,
            synonyms=all_synonyms,
            antonyms=all_antonyms,
            pronunciation=first_success.get("pronunciation") if first_success else None
        )

    def _save_word_sync(self, word_node: WordNode, batch_num: int = 0, 
                        processing_time: float = 0.0):
        """Save word to database - thread safe"""
        with self.db_lock:
            cursor = self.connection.cursor()
            
            try:
                cursor.execute('''
                    INSERT OR REPLACE INTO words
                    (word, vector_hash, pos, complexity, domain, etymology, 
                     pronunciation, batch_number, processing_time, source_models)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    word_node.name,
                    word_node.vector_hash,
                    word_node.pos,
                    word_node.complexity,
                    word_node.domain,
                    word_node.etymology,
                    word_node.pronunciation,
                    batch_num,
                    processing_time,
                    json.dumps(list(word_node.model_sources.keys()))
                ))
                
                word_id = cursor.lastrowid
                
                for model_name, details in word_node.model_sources.items():
                    if details.get("parse_success"):
                        for tag in details.get("tags", []):
                            cursor.execute('''
                                INSERT OR IGNORE INTO tags (word_id, tag, source_model)
                                VALUES (?, ?, ?)
                            ''', (word_id, tag, model_name))
                
                for model_name, details in word_node.model_sources.items():
                    if details.get("parse_success"):
                        for related in details.get("related_words", []):
                            cursor.execute('''
                                INSERT OR IGNORE INTO related_words 
                                (source_word_id, target_word, source_model)
                                VALUES (?, ?, ?)
                            ''', (word_id, related, model_name))
                
                for example in word_node.examples:
                    cursor.execute('''
                        INSERT INTO examples (word_id, example, source_model)
                        VALUES (?, ?, ?)
                    ''', (word_id, example, "combined"))
                
                for definition in word_node.definitions or []:
                    cursor.execute('''
                        INSERT INTO definitions (word_id, definition, source_model)
                        VALUES (?, ?, ?)
                    ''', (word_id, definition, "combined"))
                
                for synonym in word_node.synonyms or []:
                    cursor.execute('''
                        INSERT OR IGNORE INTO synonyms (word_id, synonym, source_model)
                        VALUES (?, ?, ?)
                    ''', (word_id, synonym, "combined"))
                
                for antonym in word_node.antonyms or []:
                    cursor.execute('''
                        INSERT OR IGNORE INTO antonyms (word_id, antonym, source_model)
                        VALUES (?, ?, ?)
                    ''', (word_id, antonym, "combined"))
                
                self.connection.commit()
                
                text_for_embedding = (
                    f"{word_node.name}. "
                    f"{word_node.pos}. "
                    f"{' '.join(word_node.tags)}. "
                    f"{' '.join(word_node.definitions or [''])}"
                )
                
                embedding = self.embedder.encode([text_for_embedding])[0].tolist()
                
                metadata = {
                    "name": word_node.name,
                    "tags": json.dumps(sorted(list(word_node.tags))),
                    "related_words": json.dumps(sorted(list(word_node.related_words))),
                    "examples": json.dumps(word_node.examples),
                    "vector_hash": word_node.vector_hash,
                    "definitions": json.dumps(word_node.definitions or []),
                    "pos": word_node.pos or "",
                    "complexity": word_node.complexity or "medium",
                    "domain": word_node.domain or "general",
                    "etymology": word_node.etymology or "",
                    "synonyms": json.dumps(sorted(list(word_node.synonyms or []))),
                    "antonyms": json.dumps(sorted(list(word_node.antonyms or []))),
                    "pronunciation": word_node.pronunciation or "",
                    "batch": batch_num,
                    "processing_time": processing_time,
                    "timestamp": datetime.now().isoformat()
                }
                
                self.collection.upsert(
                    embeddings=[embedding],
                    metadatas=[metadata],
                    ids=[word_node.vector_hash]
                )
                
                self.processed_words.add(word_node.name)
                self.word_cache[word_node.name] = word_node.vector_hash
                
                self.stats["total_words"] += 1
                self.stats["successful"] += 1
                self.stats["total_time"] += processing_time
                if self.stats["total_words"] > 0:
                    self.stats["avg_time_per_word"] = self.stats["total_time"] / self.stats["total_words"]
                
            except Exception as e:
                self.connection.rollback()
                print(f"Error saving word {word_node.name}: {e}")
                self.stats["failed"] += 1
                raise

    def get_word_details_sync(self, word: str) -> Dict[str, Any]:
        """Get word details synchronously"""
        results = self.collection.query(
            query_texts=[word],
            n_results=1,
            include=["metadatas", "distances"]
        )
        
        if results["metadatas"] and results["metadatas"][0]:
            metadata = results["metadatas"][0][0]
            
            metadata["tags"] = json.loads(metadata.get("tags", "[]"))
            metadata["related_words"] = json.loads(metadata.get("related_words", "[]"))
            metadata["examples"] = json.loads(metadata.get("examples", "[]"))
            metadata["definitions"] = json.loads(metadata.get("definitions", "[]"))
            metadata["synonyms"] = json.loads(metadata.get("synonyms", "[]"))
            metadata["antonyms"] = json.loads(metadata.get("antonyms", "[]"))
            
            return metadata
        
        return None

    async def get_word_details(self, word: str) -> Dict[str, Any]:
        """Get word details asynchronously"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.get_word_details_sync, word)

    async def search_similar(self, query: str, limit: int = 10, 
                            threshold: float = 0.5, include_details: bool = True) -> List[Dict[str, Any]]:
        """Search for similar words"""
        query_embedding = self.embedder.encode([query])[0].tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit * 2,
            include=["metadatas", "distances"]
        )
        
        similar_words = []
        if results["metadatas"] and results["metadatas"][0]:
            for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
                similarity = 1 - distance
                if similarity >= threshold:
                    if include_details:
                        metadata["tags"] = json.loads(metadata.get("tags", "[]"))
                        metadata["related_words"] = json.loads(metadata.get("related_words", "[]"))
                        metadata["examples"] = json.loads(metadata.get("examples", "[]"))
                        metadata["definitions"] = json.loads(metadata.get("definitions", "[]"))
                        metadata["synonyms"] = json.loads(metadata.get("synonyms", "[]"))
                        metadata["antonyms"] = json.loads(metadata.get("antonyms", "[]"))
                    
                    metadata["similarity"] = float(similarity)
                    similar_words.append(metadata)
                    
                    if len(similar_words) >= limit:
                        break
        
        return similar_words

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        cursor = self.connection.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM words")
        total_words = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT tag) FROM tags")
        unique_tags = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM related_words")
        total_relations = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT complexity, COUNT(*) as count
            FROM words
            WHERE complexity IS NOT NULL
            GROUP BY complexity
            ORDER BY count DESC
        ''')
        complexity_dist = dict(cursor.fetchall())
        
        cursor.execute('''
            SELECT pos, COUNT(*) as count
            FROM words
            WHERE pos IS NOT NULL AND pos != ''
            GROUP BY pos
            ORDER BY count DESC
        ''')
        pos_dist = dict(cursor.fetchall())
        
        cursor.execute('''
            SELECT domain, COUNT(*) as count
            FROM words
            WHERE domain IS NOT NULL AND domain != ''
            GROUP BY domain
            ORDER BY count DESC
        ''')
        domain_dist = dict(cursor.fetchall())
        
        memory_info = {}
        if torch.cuda.is_available():
            memory_info = {
                "allocated_gb": torch.cuda.memory_allocated() / 1e9,
                "reserved_gb": torch.cuda.memory_reserved() / 1e9
            }
        
        db_size = os.path.getsize(str(DB_PATH)) / (1024 * 1024) if os.path.exists(str(DB_PATH)) else 0
        
        return {
            "total_words": total_words,
            "unique_tags": unique_tags,
            "total_relations": total_relations,
            "complexity_distribution": complexity_dist,
            "pos_distribution": pos_dist,
            "domain_distribution": domain_dist,
            "memory_info": memory_info,
            "database_size_mb": db_size,
            "processing_stats": self.stats
        }

    async def export_database(self, format: str = "json", 
                            include_vectors: bool = False) -> Dict[str, Any]:
        """Export database"""
        if format.lower() == "json":
            return await self._export_json(include_vectors)
        elif format.lower() == "csv":
            return await self._export_csv()
        else:
            raise ValueError(f"Unsupported format: {format}")

    async def _export_json(self, include_vectors: bool) -> Dict[str, Any]:
        """Export as JSON"""
        if include_vectors:
            all_data = self.collection.get(include=["metadatas", "embeddings"])
        else:
            all_data = self.collection.get(include=["metadatas"])
        
        database = {}
        for i, metadata in enumerate(all_data["metadatas"]):
            if metadata:
                parsed_metadata = metadata.copy()
                parsed_metadata["tags"] = json.loads(metadata.get("tags", "[]"))
                parsed_metadata["related_words"] = json.loads(metadata.get("related_words", "[]"))
                parsed_metadata["examples"] = json.loads(metadata.get("examples", "[]"))
                parsed_metadata["definitions"] = json.loads(metadata.get("definitions", "[]"))
                parsed_metadata["synonyms"] = json.loads(metadata.get("synonyms", "[]"))
                parsed_metadata["antonyms"] = json.loads(metadata.get("antonyms", "[]"))
                
                if include_vectors and "embeddings" in all_data and i < len(all_data["embeddings"]):
                    parsed_metadata["embedding"] = all_data["embeddings"][i]
                
                database[metadata["name"]] = parsed_metadata
        
        export_data = {
            "metadata": {
                "export_date": datetime.now().isoformat(),
                "word_count": len(database),
                "format": "json",
                "includes_vectors": include_vectors
            },
            "words": database
        }
        
        return export_data

    async def _export_csv(self) -> Dict[str, Any]:
        """Export as CSV"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            SELECT w.*, 
                   GROUP_CONCAT(DISTINCT t.tag) as tags,
                   GROUP_CONCAT(DISTINCT rw.target_word) as related_words
            FROM words w
            LEFT JOIN tags t ON w.id = t.word_id
            LEFT JOIN related_words rw ON w.id = rw.source_word_id
            GROUP BY w.id
        ''')
        
        rows = cursor.fetchall()
        data = [dict(row) for row in rows]
        
        return {
            "metadata": {
                "export_date": datetime.now().isoformat(),
                "word_count": len(data),
                "format": "csv"
            },
            "words": data
        }

    def close(self):
        """Cleanup resources"""
        try:
            if self.connection:
                self.connection.close()
            if self.llm_manager:
                for model_type in list(self.llm_manager.pipelines.keys()):
                    self.llm_manager.unload_model(model_type)
        except:
            pass
        finally:
            gc.collect()

# ============ GLOBAL STATE ============
class EnhancedGlobalState:
    def __init__(self):
        self.processor = None
        self.training_manager = ParallelTrainingManager()
        self.training_status = TrainingStatus()
        self.training_start_time = None
        self.total_words_to_process = 0
        self.active_tasks = {}

    async def initialize_processor(self, reset: bool = False):
        """Initialize the processor"""
        if not self.processor:
            self.processor = EnhancedBatchProcessor()
            await asyncio.get_event_loop().run_in_executor(
                None, self.processor.initialize, reset
            )
        return self.processor

    def update_training_status_from_queue(self):
        """Update training status from queue"""
        try:
            while not self.training_manager.status_queue.empty():
                update = self.training_manager.status_queue.get_nowait()
                
                for key, value in update.items():
                    if hasattr(self.training_status, key):
                        setattr(self.training_status, key, value)
                
                if 'training_complete' in update:
                    self.training_status.is_training = False
        except queue.Empty:
            pass
        
        if torch.cuda.is_available():
            self.training_status.memory_usage = {
                "allocated_gb": torch.cuda.memory_allocated() / 1e9,
                "reserved_gb": torch.cuda.memory_reserved() / 1e9
            }

global_state = EnhancedGlobalState()

# ============ FASTAPI APP ============
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager"""
    print("\n" + "="*70)
    print("WORD VECTOR DATABASE API - Starting...")
    print("="*70)
    yield
    print("\n" + "="*70)
    print("WORD VECTOR DATABASE API - Shutting down...")
    print("="*70)
    if global_state.training_manager.training_active:
        global_state.training_manager.stop_training()
    if global_state.processor:
        global_state.processor.close()

app = FastAPI(
    title="Word Vector Database API",
    description="API for building and querying word vector database with parallel training",
    version="2.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ============ UTILITY FUNCTIONS ============
async def get_system_status() -> SystemStatus:
    """Get system status"""
    gpu_available = torch.cuda.is_available()
    gpu_name = None
    gpu_memory = None
    
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    system_memory = None
    try:
        import psutil
        system_memory = psutil.virtual_memory().total / 1e9
    except:
        pass
    
    disk_usage = {}
    try:
        import shutil
        total, used, free = shutil.disk_usage(str(USER_HOME))
        disk_usage = {
            "total_gb": total / 1e9,
            "used_gb": used / 1e9,
            "free_gb": free / 1e9,
            "percent_used": (used / total) * 100
        }
    except:
        pass
    
    return SystemStatus(
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        system_memory=system_memory,
        disk_usage=disk_usage,
        python_version=sys.version,
        torch_version=torch.__version__
    )

# ============ API ENDPOINTS ============
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Word Vector Database API with Parallel Training",
        "version": "2.1.0",
        "features": ["Parallel training", "FastAPI compatibility", "Thread-safe operations"],
        "endpoints": {
            "/docs": "Interactive API documentation",
            "/health": "Health check",
            "/status": "System status",
            "/analyze": "Analyze a word",
            "/analyze/batch": "Analyze multiple words",
            "/train": "Start training (parallel)",
            "/train/status": "Training status",
            "/train/stop": "Stop training",
            "/word/{word}": "Get word details",
            "/search": "Search similar words",
            "/database/stats": "Database statistics",
            "/database/export": "Export database"
        }
    }

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "database_initialized": global_state.processor is not None,
        "training_active": global_state.training_manager.training_active
    }

@app.get("/status")
async def system_status():
    """System status"""
    return await get_system_status()

@app.post("/analyze")
async def analyze_word(request: WordRequest):
    """Analyze a single word"""
    try:
        processor = await global_state.initialize_processor()
        
        start_time = time.time()
        result = await processor.process_single_word(request.word, request.context)
        processing_time = time.time() - start_time
        
        return {
            "word": request.word,
            "analysis": result,
            "processing_time": processing_time,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/batch")
async def analyze_batch(request: BatchRequest, background_tasks: BackgroundTasks):
    """Analyze multiple words"""
    try:
        valid_words = [w.strip().lower() for w in request.words if w.strip().isalpha()]
        
        if not valid_words:
            raise HTTPException(status_code=400, detail="No valid words")
        
        task_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        
        async def process_batch():
            processor = await global_state.initialize_processor()
            results = []
            for word in valid_words:
                try:
                    result = await processor.process_single_word(word, force=request.force_reprocess)
                    results.append({"word": word, "success": True, "data": result})
                except Exception as e:
                    results.append({"word": word, "success": False, "error": str(e)})
            
            global_state.active_tasks[task_id] = {
                "status": "completed",
                "results": results,
                "completed_at": datetime.now().isoformat()
            }
        
        background_tasks.add_task(process_batch)
        
        global_state.active_tasks[task_id] = {
            "status": "processing",
            "word_count": len(valid_words),
            "started_at": datetime.now().isoformat()
        }
        
        return {
            "task_id": task_id,
            "status": "started",
            "word_count": len(valid_words),
            "check_status": f"/tasks/{task_id}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Get task status"""
    if task_id not in global_state.active_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return global_state.active_tasks[task_id]

@app.post("/train")
async def start_training(config: TrainingConfig):
    """Start training in parallel thread"""
    if global_state.training_manager.training_active:
        raise HTTPException(status_code=400, detail="Training already in progress")
    
    processor = await global_state.initialize_processor()
    
    # Start training in separate thread
    success = global_state.training_manager.start_training(processor, config)
    
    if not success:
        raise HTTPException(status_code=500, detail="Failed to start training")
    
    global_state.training_status.is_training = True
    global_state.training_start_time = time.time()
    
    return {
        "message": "Training started in parallel thread",
        "config": config.model_dump(),
        "note": "Training runs independently - API remains fully responsive",
        "status_url": "/train/status",
        "stop_url": "/train/stop"
    }

@app.post("/train/stop")
async def stop_training():
    """Stop training"""
    if not global_state.training_manager.training_active:
        raise HTTPException(status_code=400, detail="No training in progress")
    
    global_state.training_manager.stop_training()
    global_state.training_status.is_training = False
    
    return {
        "message": "Training stopped",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/train/status")
async def get_training_status():
    """Training status"""
    # Update from queue
    global_state.update_training_status_from_queue()
    
    if global_state.training_start_time and global_state.training_status.is_training:
        elapsed = time.time() - global_state.training_start_time
        global_state.training_status.elapsed_time = elapsed
        
        if global_state.training_status.words_processed > 0:
            rate = global_state.training_status.words_processed / elapsed
            remaining = global_state.training_status.total_words - global_state.training_status.words_processed
            if rate > 0:
                global_state.training_status.estimated_time_remaining = remaining / rate
    
    return global_state.training_status

@app.get("/word/{word}")
async def get_word(word: str):
    """Get word details"""
    try:
        processor = await global_state.initialize_processor()
        result = await processor.get_word_details(word)
        
        if not result:
            raise HTTPException(status_code=404, detail=f"Word '{word}' not found")
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search_words(query: SearchQuery):
    """Search similar words"""
    try:
        processor = await global_state.initialize_processor()
        results = await processor.search_similar(
            query.query, query.limit, query.threshold, query.include_details
        )
        
        return {
            "query": query.query,
            "results": results,
            "count": len(results),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/database/stats")
async def get_stats():
    """Database statistics"""
    try:
        processor = await global_state.initialize_processor()
        stats = processor.get_statistics()
        
        # Update training status from queue
        global_state.update_training_status_from_queue()
        
        return {
            "statistics": stats,
            "training_status": global_state.training_status.model_dump(),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/database/export")
async def export_db(config: ExportConfig):
    """Export database"""
    try:
        processor = await global_state.initialize_processor()
        data = await processor.export_database(config.format, config.include_vectors)
        
        filename = f"word_db_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = EXPORT_DIR / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return {
            "message": "Database exported",
            "filename": filename,
            "filepath": str(filepath),
            "word_count": data["metadata"]["word_count"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============ MAIN ============
def main():
    """Main function"""
    print("""
╔═══════════════════════════════════════════════════════════╗
║    WORD VECTOR DATABASE BUILDER - Windows 10              ║
║    Using Mistral 7B + Qwen 2.5 7B                         ║
║    With Parallel Training Support                         ║
╚═══════════════════════════════════════════════════════════╝
""")
    
    print("\nSystem Information:")
    print("-" * 50)
    
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    else:
        print("ℹ No GPU - using CPU")
    
    print(f"✓ Python: {sys.version.split()[0]}")
    print(f"✓ PyTorch: {torch.__version__}")
    print(f"✓ Cache directory: {CACHE_DIR}")
    print(f"✓ Database: {DB_PATH}")
    print("-" * 50)
    
    print(f"\n🚀 Starting API server on http://{API_HOST}:{API_PORT}")
    print(f"📚 Docs: http://{API_HOST}:{API_PORT}/docs")
    print(f"\n⚡ Training runs in parallel - API stays responsive")
    print("\nPress Ctrl+C to stop\n")
    
    config = uvicorn.Config(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info"
    )
    
    server = uvicorn.Server(config)
    
    try:
        server.run()
    except KeyboardInterrupt:
        print("\n🛑 Server stopped")
        if global_state.training_manager.training_active:
            print("Stopping training...")
            global_state.training_manager.stop_training()
    
if __name__ == "__main__":
    main()