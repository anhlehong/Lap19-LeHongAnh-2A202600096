"""Configuration management for the project"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI Configuration (for LLM only)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-5-nano")

# Google Gemini Configuration (for Embeddings)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-2"  # Single model
GEMINI_MAX_REQUESTS_PER_MINUTE = 90  # Safe limit (actual is 100)

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# Indexing Configuration
CHUNK_SIZE = 250
CHUNK_OVERLAP = 20
TOP_K_CHUNKS = 4

# GraphRAG Configuration
BFS_MAX_DEPTH = 2
EMBEDDING_DIMENSION = 768  # Gemini embedding dimension (reduced from 3072 to fit Neo4j limit of 2048)

# Data Paths
DATA_DIR = "data/documents"
TEST_BENCHMARK_PATH = "data/test/benchmark.json"
LOGS_DIR = "logs"

# Ensure logs directory exists
os.makedirs(LOGS_DIR, exist_ok=True)
