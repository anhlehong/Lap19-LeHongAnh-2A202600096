"""Main entry point for GraphRAG vs Flat RAG comparison"""
import logging
import sys
from src.database import Neo4jDatabase
from src.indexer import Indexer
from src.retriever import Retriever
from src.evaluator import Evaluator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Main execution pipeline"""
    logger.info("=" * 80)
    logger.info("GraphRAG vs Flat RAG Comparison Project")
    logger.info("=" * 80)
    
    # Initialize database connection
    db = Neo4jDatabase()
    
    try:
        # Phase 1: Indexing
        logger.info("\n[PHASE 1] Starting Indexing Pipeline...")
        indexer = Indexer(db)
        indexer.run_full_indexing()
        
        # Phase 2: Evaluation
        logger.info("\n[PHASE 2] Starting Evaluation Pipeline...")
        retriever = Retriever(db)
        evaluator = Evaluator(retriever)
        results = evaluator.run_full_benchmark()
        
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"Total questions evaluated: {len(results)}")
        logger.info("Check the logs/ directory for detailed results")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        raise
    finally:
        # Close database connection
        db.close()


if __name__ == "__main__":
    main()
