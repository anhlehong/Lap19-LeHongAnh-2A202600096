"""Quick test script for querying Flat RAG vs GraphRAG"""
import logging
import sys
from src.database import Neo4jDatabase
from src.retriever import Retriever

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_query(query: str):
    """Test a single query with both methods"""
    logger.info("=" * 80)
    logger.info(f"Testing Query: {query}")
    logger.info("=" * 80)
    
    # Initialize
    db = Neo4jDatabase()
    retriever = Retriever(db)
    
    try:
        # Test Flat RAG
        logger.info("\n[FLAT RAG]")
        logger.info("-" * 80)
        flat_result = retriever.query_flat_rag(query)
        print(f"\nFlat RAG Answer:\n{flat_result['answer']}\n")
        
        # Test GraphRAG
        logger.info("\n[GRAPHRAG]")
        logger.info("-" * 80)
        graph_result = retriever.query_graph_rag(query)
        print(f"\nGraphRAG Answer:\n{graph_result['answer']}\n")
        
        logger.info("=" * 80)
        
    finally:
        db.close()


if __name__ == "__main__":
    # Default test questions
    test_questions = [
        "What is OpenAI?",
        "Who founded Anthropic?",
        "Which company invested $10 billion in OpenAI?",
        "AI companies co-founded by former Google employees"
    ]
    
    # Use command line argument if provided
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        test_query(query)
    else:
        print("Usage: uv run python test_query.py \"Your question here\"")
        print("\nOr run with default test questions:")
        print("=" * 80)
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n[Test {i}/{len(test_questions)}]")
            test_query(question)
            
            if i < len(test_questions):
                input("\nPress Enter to continue to next question...")
