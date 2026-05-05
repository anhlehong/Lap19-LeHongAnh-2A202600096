# GraphRAG vs Flat RAG Comparison Project

Dự án so sánh hiệu suất giữa **Flat RAG** (Retrieval-Augmented Generation) và **GraphRAG** trên bộ dữ liệu về ngành công nghiệp AI.

## 🎯 Mục tiêu

- So sánh độ chính xác của Flat RAG và GraphRAG trên các câu hỏi multi-hop
- Đo lường chi phí (tokens) và độ trễ (latency) của cả hai phương pháp
- Chứng minh ưu điểm của GraphRAG trong việc trả lời câu hỏi phức tạp

## 🏗️ Kiến trúc

### Flat RAG
1. Chunking documents → Embeddings
2. Vector search để tìm chunks tương tự
3. LLM generate answer từ chunks

### GraphRAG
1. Entity & Relation Extraction từ documents
2. Build Knowledge Graph trong Neo4j
3. Vector search để tìm seed nodes
4. BFS traversal để lấy subgraph
5. LLM generate answer từ subgraph

## 🛠️ Tech Stack

- **Python 3.12+** với `uv` package manager
- **LangChain** & **LangGraph** - Framework cho RAG pipeline
- **Neo4j** - Graph database (chạy trong Docker)
- **OpenAI API** - LLM (gpt-5-nano)
- **Google Gemini API** - Embeddings (models/embedding-001 và models/text-embedding-004)
- **Docker** - Container cho Neo4j

## 📦 Cài đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd lap19-lehonganh-2a202600096
```

### 2. Cài đặt dependencies với uv

```bash
uv sync
```

### 3. Cấu hình môi trường

File `.env` đã được tạo sẵn với các biến:

```env
# OpenAI (for LLM only)
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL_NAME=gpt-5-nano

# Google Gemini (for Embeddings)
GEMINI_API_KEY=your-google-api-key-here

# Neo4j Database
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=supersecretpassword
```

**Lưu ý quan trọng:**
- **OpenAI API**: Chỉ dùng cho LLM (gpt-5-nano) - không bị rate limit
- **Gemini API**: Dùng cho embeddings với 2 models xen kẽ:
  - `models/embedding-001` - 100 requests/minute
  - `models/text-embedding-004` - 100 requests/minute
  - Hệ thống tự động xen kẽ giữa 2 models để tránh rate limit

### 4. Khởi động Neo4j

```bash
docker-compose up -d
```

Kiểm tra Neo4j đã chạy:
- Browser UI: http://localhost:7474
- Bolt connection: bolt://localhost:7687

## 🚀 Chạy dự án

### Chạy toàn bộ pipeline (Indexing + Evaluation)

```bash
uv run main.py
```

Pipeline sẽ thực hiện:
1. **Indexing Phase**: 
   - Load 5 documents từ `data/documents/`
   - Tạo chunks và embeddings cho Flat RAG
   - Extract entities và relations cho GraphRAG
   - Build knowledge graph trong Neo4j

2. **Evaluation Phase**:
   - Load 20 câu hỏi từ `data/test/benchmark.json`
   - Chạy cả Flat RAG và GraphRAG cho mỗi câu hỏi
   - Đo latency và token usage
   - Ghi kết quả vào `logs/`

## 📊 Kết quả

Sau khi chạy xong, kiểm tra thư mục `logs/`:

- `benchmark_YYYYMMDD_HHMMSS.log` - Log chi tiết từng câu hỏi
- `results_YYYYMMDD_HHMMSS.json` - Kết quả dạng JSON

### Ví dụ kết quả

```
BENCHMARK SUMMARY
================================================================================
Total Questions: 20

FLAT RAG:
  Total Latency: 45.234s
  Average Latency: 2.262s
  Total Tokens: 15420
  Average Tokens: 771.0

GRAPHRAG:
  Total Latency: 52.891s
  Average Latency: 2.645s
  Total Tokens: 18650
  Average Tokens: 932.5

COMPARISON:
  Latency Difference: 0.383s (GraphRAG - Flat RAG)
  Token Difference: 161.5 (GraphRAG - Flat RAG)
```

## 📁 Cấu trúc thư mục

```
lap19-lehonganh-2a202600096/
├── data/
│   ├── documents/           # 5 file .txt về AI industry
│   └── test/
│       └── benchmark.json   # 20 câu hỏi test
├── logs/                    # Kết quả benchmark
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration
│   ├── database.py         # Neo4j connection
│   ├── indexer.py          # Indexing pipeline
│   ├── retriever.py        # Retrieval pipeline
│   └── evaluator.py        # Benchmark evaluation
├── docker-compose.yml      # Neo4j setup
├── main.py                 # Entry point
├── .env                    # Environment variables
└── README.md
```

## 🔍 Chi tiết Implementation

### Flat RAG Configuration
- **Chunk Size**: 250 characters (nhỏ để "dìm" Flat RAG)
- **Chunk Overlap**: 20 characters
- **Top-K**: 4 chunks
- **Embedding Model**: Google Gemini (2 models xen kẽ)
- **LLM Model**: gpt-5-nano

### GraphRAG Configuration
- **BFS Max Depth**: 2 hops
- **Seed Nodes**: Top 3 entities từ vector search
- **Entity Types**: PERSON, ORGANIZATION, PRODUCT, LOCATION, DATE, EVENT
- **Relation Types**: FOUNDED, INVESTED_IN, WORKED_AT, RELEASED, ACQUIRED, etc.
- **Embedding Model**: Google Gemini (2 models xen kẽ)
- **LLM Model**: gpt-5-nano

## 📈 Phân tích

### Khi nào Flat RAG thất bại?
- Câu hỏi multi-hop (cần kết nối thông tin từ nhiều chunks)
- Câu hỏi về temporal reasoning (thời gian, chuỗi sự kiện)
- Câu hỏi cần logic nhân quả

### Khi nào GraphRAG thắng?
- Câu hỏi về relationships (ai làm việc ở đâu, ai đầu tư vào ai)
- Câu hỏi multi-hop (A → B → C)
- Câu hỏi về chuỗi sự kiện theo thời gian

## 🧪 Testing

Để test với câu hỏi riêng:

```python
from src.database import Neo4jDatabase
from src.retriever import Retriever

db = Neo4jDatabase()
retriever = Retriever(db)

# Test Flat RAG
flat_result = retriever.query_flat_rag("Your question here")
print(flat_result["answer"])

# Test GraphRAG
graph_result = retriever.query_graph_rag("Your question here")
print(graph_result["answer"])

db.close()
```

## 🛑 Dừng Neo4j

```bash
docker-compose down
```

Để xóa luôn data:

```bash
docker-compose down -v
```

## 📝 Notes

- GraphRAG tốn nhiều tokens hơn trong phase indexing (do phải chạy LLM để extract entities)
- GraphRAG có latency cao hơn một chút trong querying (do BFS traversal)
- Nhưng GraphRAG có accuracy cao hơn rất nhiều trên câu hỏi multi-hop
- Flat RAG dễ bị "hallucination" khi không tìm đủ context

## 🤝 Credits

- **Student**: Lê Hoàng Anh - 2A202600096
- **Course**: Lab 19 - GraphRAG Implementation
- **Tech Stack**: uv, LangChain, LangGraph, Neo4j, OpenAI

## 📄 License

MIT License
