"""Evaluation and benchmarking for Flat RAG vs GraphRAG"""
import json
import logging
import time
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path
from src.config import TEST_BENCHMARK_PATH, LOGS_DIR
from src.retriever import Retriever
import tiktoken

logger = logging.getLogger(__name__)


class Evaluator:
    """Handles benchmark evaluation and logging"""
    
    def __init__(self, retriever: Retriever):
        """Initialize evaluator with retriever"""
        self.retriever = retriever
        self.encoding = tiktoken.encoding_for_model("gpt-4")
        
        # Setup log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = Path(LOGS_DIR) / f"benchmark_{timestamp}.log"
        
        # Setup file handler for detailed logging
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        logging.getLogger().addHandler(file_handler)
        
        logger.info(f"Evaluator initialized. Log file: {self.log_file}")
    
    def load_benchmark(self) -> List[Dict[str, Any]]:
        """Load benchmark questions from JSON file"""
        with open(TEST_BENCHMARK_PATH, 'r', encoding='utf-8') as f:
            benchmark = json.load(f)
        logger.info(f"Loaded {len(benchmark)} benchmark questions")
        return benchmark
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def evaluate_single_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single question with both methods"""
        question_id = question_data["id"]
        query = question_data["question"]
        expected = question_data["expected_answer"]
        query_type = question_data["query_type"]
        
        logger.info("=" * 80)
        logger.info(f"Question {question_id}: {query}")
        logger.info(f"Query Type: {query_type}")
        logger.info(f"Expected Answer: {expected}")
        logger.info("-" * 80)
        
        results = {
            "id": question_id,
            "query": query,
            "query_type": query_type,
            "expected_answer": expected
        }
        
        # Evaluate Flat RAG
        logger.info("Running Flat RAG...")
        start_time = time.time()
        flat_result = self.retriever.query_flat_rag(query)
        flat_latency = time.time() - start_time
        
        flat_prompt_tokens = self.count_tokens(flat_result["context"] + query)
        flat_completion_tokens = self.count_tokens(flat_result["answer"])
        
        results["flat_rag"] = {
            "answer": flat_result["answer"],
            "latency_seconds": round(flat_latency, 3),
            "prompt_tokens": flat_prompt_tokens,
            "completion_tokens": flat_completion_tokens,
            "total_tokens": flat_prompt_tokens + flat_completion_tokens
        }
        
        logger.info(f"Flat RAG Answer: {flat_result['answer']}")
        logger.info(f"Flat RAG Latency: {flat_latency:.3f}s")
        logger.info(f"Flat RAG Tokens: {flat_prompt_tokens} prompt + {flat_completion_tokens} completion")
        logger.info("-" * 80)
        
        # Evaluate GraphRAG
        logger.info("Running GraphRAG...")
        start_time = time.time()
        graph_result = self.retriever.query_graph_rag(query)
        graph_latency = time.time() - start_time
        
        graph_prompt_tokens = self.count_tokens(graph_result["context"] + query)
        graph_completion_tokens = self.count_tokens(graph_result["answer"])
        
        results["graph_rag"] = {
            "answer": graph_result["answer"],
            "latency_seconds": round(graph_latency, 3),
            "prompt_tokens": graph_prompt_tokens,
            "completion_tokens": graph_completion_tokens,
            "total_tokens": graph_prompt_tokens + graph_completion_tokens
        }
        
        logger.info(f"GraphRAG Answer: {graph_result['answer']}")
        logger.info(f"GraphRAG Latency: {graph_latency:.3f}s")
        logger.info(f"GraphRAG Tokens: {graph_prompt_tokens} prompt + {graph_completion_tokens} completion")
        logger.info("=" * 80)
        
        return results
    
    def run_full_benchmark(self) -> List[Dict[str, Any]]:
        """Run complete benchmark evaluation"""
        logger.info("=" * 80)
        logger.info("STARTING FULL BENCHMARK EVALUATION")
        logger.info("=" * 80)
        
        benchmark = self.load_benchmark()
        all_results = []
        
        for question_data in benchmark:
            result = self.evaluate_single_question(question_data)
            all_results.append(result)
        
        # Calculate summary statistics
        self.log_summary(all_results)
        
        # Save results to JSON
        results_file = Path(LOGS_DIR) / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to: {results_file}")
        
        return all_results
    
    def log_summary(self, results: List[Dict[str, Any]]):
        """Log summary statistics"""
        logger.info("=" * 80)
        logger.info("BENCHMARK SUMMARY")
        logger.info("=" * 80)
        
        total_questions = len(results)
        
        # Flat RAG statistics
        flat_total_latency = sum(r["flat_rag"]["latency_seconds"] for r in results)
        flat_total_tokens = sum(r["flat_rag"]["total_tokens"] for r in results)
        flat_avg_latency = flat_total_latency / total_questions
        flat_avg_tokens = flat_total_tokens / total_questions
        
        # GraphRAG statistics
        graph_total_latency = sum(r["graph_rag"]["latency_seconds"] for r in results)
        graph_total_tokens = sum(r["graph_rag"]["total_tokens"] for r in results)
        graph_avg_latency = graph_total_latency / total_questions
        graph_avg_tokens = graph_total_tokens / total_questions
        
        logger.info(f"Total Questions: {total_questions}")
        logger.info("")
        logger.info("FLAT RAG:")
        logger.info(f"  Total Latency: {flat_total_latency:.3f}s")
        logger.info(f"  Average Latency: {flat_avg_latency:.3f}s")
        logger.info(f"  Total Tokens: {flat_total_tokens}")
        logger.info(f"  Average Tokens: {flat_avg_tokens:.1f}")
        logger.info("")
        logger.info("GRAPHRAG:")
        logger.info(f"  Total Latency: {graph_total_latency:.3f}s")
        logger.info(f"  Average Latency: {graph_avg_latency:.3f}s")
        logger.info(f"  Total Tokens: {graph_total_tokens}")
        logger.info(f"  Average Tokens: {graph_avg_tokens:.1f}")
        logger.info("")
        logger.info("COMPARISON:")
        logger.info(f"  Latency Difference: {graph_avg_latency - flat_avg_latency:.3f}s (GraphRAG - Flat RAG)")
        logger.info(f"  Token Difference: {graph_avg_tokens - flat_avg_tokens:.1f} (GraphRAG - Flat RAG)")
        logger.info("=" * 80)
