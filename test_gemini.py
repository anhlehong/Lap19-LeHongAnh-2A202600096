"""Test Gemini Embeddings API"""
import logging
from src.gemini_embeddings import GeminiEmbeddings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_gemini():
    """Test Gemini embeddings"""
    logger.info("Testing Gemini Embeddings...")
    
    try:
        # Initialize
        embeddings = GeminiEmbeddings()
        
        # Test single embedding
        logger.info("\nTest 1: Single embedding")
        text = "OpenAI is an AI research laboratory."
        embedding = embeddings.embed_query(text)
        logger.info(f"✅ Embedding dimension: {len(embedding)}")
        logger.info(f"✅ First 5 values: {embedding[:5]}")
        
        # Test multiple embeddings (alternating models)
        logger.info("\nTest 2: Multiple embeddings (alternating models)")
        texts = [
            "Google DeepMind is a British AI company.",
            "Anthropic was founded by former OpenAI researchers.",
            "Meta released the Llama 3 model family.",
            "Microsoft invested $10 billion in OpenAI."
        ]
        
        embeddings_list = embeddings.embed_documents(texts)
        logger.info(f"✅ Generated {len(embeddings_list)} embeddings")
        
        # Show stats
        stats = embeddings.get_stats()
        logger.info("\nEmbedding Statistics:")
        logger.info(f"  Model: {stats['model']}")
        logger.info(f"  Requests: {stats['requests']}/{stats['max_per_minute']}")
        logger.info(f"  Dimensionality: {stats['output_dimensionality']}")
        
        logger.info("\n✅ All tests passed!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    test_gemini()
