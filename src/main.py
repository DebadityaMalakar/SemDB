"""
Cross-Platform Word Vector Database Builder
Compatible with Google Colab and Local/Server environments
"""

import json, hashlib, time, gc, os, subprocess, sys, importlib
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from datetime import datetime
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# ============ ENVIRONMENT DETECTION ============
class Environment(Enum):
    COLAB = "colab"
    LOCAL = "local"
    SERVER = "server"

def detect_environment() -> Environment:
    try:
        import google.colab
        return Environment.COLAB
    except ImportError:
        if os.environ.get('DISPLAY') is None and not sys.stdout.isatty():
            return Environment.SERVER
        return Environment.LOCAL

def get_environment_choice() -> Environment:
    print("\n" + "="*70)
    print("ENVIRONMENT SELECTION")
    print("="*70)
    
    detected = detect_environment()
    print(f"\nAuto-detected: {detected.value.upper()}")
    print("\nSelect environment:")
    print("  1. Google Colab")
    print("  2. Local machine")
    print("  3. Server/Headless")
    print("  4. Auto-detect (recommended)")
    
    while True:
        choice = input("\nChoice (1-4) [4]: ").strip() or "4"
        
        if choice == "4":
            print(f"✓ Using: {detected.value.upper()}")
            return detected
        elif choice == "1":
            return Environment.COLAB
        elif choice == "2":
            return Environment.LOCAL
        elif choice == "3":
            return Environment.SERVER
        else:
            print("Invalid. Enter 1-4.")

def configure_paths(env: Environment) -> Dict[str, str]:
    if env == Environment.COLAB:
        base = "/content"
    else:
        print("\nUse custom directory for data?")
        if input("(y/n) [n]: ").strip().lower() == 'y':
            while True:
                path = input("Enter path: ").strip()
                path = os.path.expanduser(path)
                if os.path.exists(path) or input(f"Create {path}? (y/n): ").lower() == 'y':
                    try:
                        os.makedirs(path, exist_ok=True)
                        base = path
                        break
                    except Exception as e:
                        print(f"Error: {e}")
        else:
            base = os.path.join(os.getcwd(), "word_database_data")
            os.makedirs(base, exist_ok=True)
    
    paths = {
        "base": base,
        "cache": os.path.join(base, "model_cache"),
        "database": os.path.join(base, "word_database.db"),
        "chroma": os.path.join(base, "chroma_db"),
        "exports": os.path.join(base, "exports"),
        "logs": os.path.join(base, "logs")
    }
    
    for k, p in paths.items():
        if k != "database":
            os.makedirs(p, exist_ok=True)
    
    print(f"\n✓ Data location: {base}")
    return paths

def get_api_config(env: Environment) -> Dict[str, Any]:
    print("\n" + "="*70)
    print("API CONFIGURATION")
    print("="*70)
    
    if env == Environment.COLAB:
        use_ngrok = input("\nUse ngrok for external access? (y/n) [n]: ").lower() == 'y'
        config = {"host": "0.0.0.0", "port": 8000, "use_ngrok": use_ngrok}
    else:
        host = input("\nHost [127.0.0.1]: ").strip() or "127.0.0.1"
        port = int(input("Port [8000]: ").strip() or "8000")
        config = {"host": host, "port": port, "use_ngrok": False}
    
    print("\nAPI Key:")
    print("  1. Generate random")
    print("  2. Custom")
    print("  3. None (not secure)")
    
    choice = input("Choice (1-3) [1]: ").strip() or "1"
    if choice == "1":
        config["api_key"] = hashlib.sha256(str(time.time()).encode()).hexdigest()[:32]
        print(f"✓ Key: {config['api_key']}")
    elif choice == "2":
        config["api_key"] = input("Enter key: ").strip()
    else:
        config["api_key"] = ""
        print("⚠️  No authentication")
    
    return config

# Initialize
print("Initializing...")
ENV = get_environment_choice()
PATHS = configure_paths(ENV)
API_CFG = get_api_config(ENV)

CACHE_DIR = PATHS["cache"]
DB_PATH = PATHS["database"]
CHROMA_PATH = PATHS["chroma"]
API_HOST = API_CFG["host"]
API_PORT = API_CFG["port"]
API_KEY = API_CFG["api_key"]
USE_NGROK = API_CFG.get("use_ngrok", False)

BATCH_SIZE = 10
MAX_WORDS = 100
USE_4BIT = True
FORCE_CPU = False

# ============ PACKAGE INSTALLATION ============
def install_packages():
    print("\n" + "="*70)
    print("INSTALLING PACKAGES")
    print("="*70)
    
    packages = [
        "torch", "transformers", "accelerate", "bitsandbytes",
        "chromadb", "sentence-transformers", "fastapi",
        "uvicorn[standard]", "pydantic", "nltk", "httpx"
    ]
    
    if USE_NGROK:
        packages.append("pyngrok")
    
    for pkg in packages:
        pkg_name = pkg.split('[')[0]
        try:
            importlib.import_module(pkg_name.replace('-', '_'))
            print(f"✓ {pkg_name}")
        except ImportError:
            print(f"  Installing {pkg}...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
    
    import nltk
    for data in ['words', 'punkt', 'wordnet']:
        try:
            nltk.data.find(f'corpora/{data}')
        except LookupError:
            nltk.download(data, quiet=True)
    print("✓ All packages ready")

install_packages()

# Import after installation
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
import chromadb
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import uvicorn
from contextlib import asynccontextmanager
import asyncio

if USE_NGROK:
    from pyngrok import ngrok
    token = input("\nNgrok token (or Enter): ").strip()
    if token:
        ngrok.set_auth_token(token)

# ============ DATA MODELS ============
class WordRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=50)
    context: Optional[str] = None

class TrainingConfig(BaseModel):
    max_words: int = Field(MAX_WORDS, ge=1, le=1000)
    batch_size: int = Field(BATCH_SIZE, ge=1, le=50)
    models: List[str] = Field(["mistral", "qwen"])

class TrainingStatus(BaseModel):
    is_training: bool = False
    words_processed: int = 0
    total_words: int = 0
    current_word: Optional[str] = None

# ============ LLM MANAGER ============
class LLMManager:
    def __init__(self):
        self.models = {}
        self.model_names = {
            "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
            "qwen": "Qwen/Qwen2.5-7B-Instruct"
        }
    
    def load_model(self, model_type: str):
        name = self.model_names[model_type]
        if name in self.models:
            return self.models[name]
        
        print(f"\nLoading {model_type}...")
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=CACHE_DIR)
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token
        
        kwargs = {"cache_dir": CACHE_DIR, "torch_dtype": torch.float16}
        if torch.cuda.is_available() and not FORCE_CPU:
            kwargs["device_map"] = "auto"
            if USE_4BIT:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16
                )
        
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                       max_new_tokens=400, temperature=0.1)
        self.models[name] = pipe
        print(f"✓ {model_type} loaded")
        return pipe
    
    def analyze(self, model_type: str, word: str) -> Dict:
        pipe = self.load_model(model_type)
        prompt = f"""Analyze "{word}" and output JSON only:
{{
  "word": "{word}",
  "tags": ["tag1", "tag2", "tag3"],
  "related_words": ["word1", "word2", "word3"],
  "examples": ["example1", "example2"],
  "definitions": ["def1"],
  "pos": "noun/verb/etc",
  "complexity": "simple/medium/complex"
}}"""
        
        result = pipe(prompt, return_full_text=False)
        return {"response": result[0]['generated_text'], "model": model_type}

# ============ PROCESSOR ============
class Processor:
    def __init__(self):
        self.llm = LLMManager()
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.db = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.db.get_or_create_collection("words")
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self._init_db()
    
    def _init_db(self):
        self.conn.execute('''CREATE TABLE IF NOT EXISTS words
            (id INTEGER PRIMARY KEY, word TEXT UNIQUE, data TEXT)''')
        self.conn.commit()
    
    async def process_word(self, word: str, models: List[str]) -> Dict:
        analyses = {}
        for m in models:
            try:
                analyses[m] = self.llm.analyze(m, word)
            except Exception as e:
                analyses[m] = {"error": str(e)}
        
        # Save to DB
        data = json.dumps({"word": word, "analyses": analyses})
        self.conn.execute("INSERT OR REPLACE INTO words VALUES (NULL, ?, ?)",
                         (word, data))
        self.conn.commit()
        
        # Vector DB
        emb = self.embedder.encode([word])[0].tolist()
        self.collection.upsert(ids=[word], embeddings=[emb],
                              metadatas=[{"word": word}])
        
        return {"word": word, "analyses": analyses}

# ============ GLOBAL STATE ============
class State:
    def __init__(self):
        self.processor = None
        self.status = TrainingStatus()
    
    async def init(self):
        if not self.processor:
            self.processor = Processor()

state = State()

# ============ FASTAPI ============
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n" + "="*70)
    print("API STARTING")
    print("="*70)
    yield
    print("\nAPI STOPPING")

app = FastAPI(title="Word Vector DB", version="2.0", lifespan=lifespan)

security = HTTPBearer(auto_error=False)

async def verify_key(cred: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    if API_KEY and (not cred or cred.credentials != API_KEY):
        raise HTTPException(401, "Invalid API key")

@app.get("/")
async def root():
    return {
        "app": "Word Vector Database",
        "environment": ENV.value,
        "endpoints": ["/", "/health", "/analyze", "/train", "/train/status"]
    }

@app.get("/health")
async def health():
    return {"status": "ok", "training": state.status.is_training}

@app.post("/analyze")
async def analyze(req: WordRequest, _=Depends(verify_key)):
    await state.init()
    result = await state.processor.process_word(req.word, ["mistral"])
    return result

@app.post("/train")
async def train(cfg: TrainingConfig, bg: BackgroundTasks, _=Depends(verify_key)):
    if state.status.is_training:
        raise HTTPException(400, "Training in progress")
    
    bg.add_task(run_training, cfg)
    return {"message": "Training started", "check": "/train/status"}

@app.get("/train/status")
async def train_status():
    return state.status

async def run_training(cfg: TrainingConfig):
    await state.init()
    state.status.is_training = True
    
    import nltk
    from nltk.corpus import words as nltk_words
    words = list(set(w.lower() for w in nltk_words.words() if w.isalpha()))[:cfg.max_words]
    
    state.status.total_words = len(words)
    
    for i, word in enumerate(words):
        if not state.status.is_training:
            break
        state.status.current_word = word
        state.status.words_processed = i + 1
        try:
            await state.processor.process_word(word, cfg.models)
        except:
            pass
    
    state.status.is_training = False

# ============ MAIN ============
def main():
    print(f"""
╔═══════════════════════════════════════════════════════════╗
║         WORD VECTOR DATABASE - {ENV.value.upper():^19}          ║
╚═══════════════════════════════════════════════════════════╝
""")
    
    print(f"Data: {PATHS['base']}")
    print(f"GPU: {'✓' if torch.cuda.is_available() else '✗'}")
    
    if USE_NGROK and ENV == Environment.COLAB:
        try:
            url = ngrok.connect(API_PORT)
            print(f"\n✓ Public URL: {url}")
        except Exception as e:
            print(f"\n✗ Ngrok failed: {e}")
    
    print(f"\nStarting server: http://{API_HOST}:{API_PORT}")
    print("Docs: /docs")
    
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")

if __name__ == "__main__":
    main()