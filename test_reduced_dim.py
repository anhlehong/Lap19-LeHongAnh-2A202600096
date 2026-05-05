"""Test Gemini embeddings with reduced dimensions"""
import logging
from google import genai
from src.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODELS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_reduced_dimensions():
    """Test if we can get reduced dimensions from Gemini"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    test_text = "This is a test sentence."
    
    logger.info("Testing reduced dimensions:")
    logger.info("=" * 60)
    
    # Try different output dimensions
    target_dims = [768, 1024, 1536, 2048]
    
    for model in GEMINI_EMBEDDING_MODELS[:1]:  # Test with first model only
        logger.info(f"\nTesting {model}:")
        
        for dim in target_dims:
            try:
                result = client.models.embed_content(
                    model=model,
                    contents=test_text,
                    config={
                        "output_dimensionality": dim
                    }
                )
                
                if hasattr(result, 'embeddings') and len(result.embeddings) > 0:
                    embedding = result.embeddings[0].values
                    actual_dim = len(embedding)
                    logger.info(f"  ✅ Requested {dim} → Got {actual_dim} dimensions")
                else:
                    logger.error(f"  ❌ Requested {dim} → No embedding returned")
                    
            except Exception as e:
                logger.error(f"  ❌ Requested {dim} → Error: {e}")
    
    logger.info("=" * 60)

if __name__ == "__main__":
    test_reduced_dimensions()
