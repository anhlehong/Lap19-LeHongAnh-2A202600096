"""Test embedding dimensions for all 3 Gemini models"""
import logging
from google import genai
from src.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODELS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_dimensions():
    """Test embedding dimensions for each model"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    test_text = "This is a test sentence."
    
    logger.info("Testing embedding dimensions for all models:")
    logger.info("=" * 60)
    
    dimensions = {}
    
    for model in GEMINI_EMBEDDING_MODELS:
        try:
            result = client.models.embed_content(
                model=model,
                contents=test_text
            )
            
            if hasattr(result, 'embeddings') and len(result.embeddings) > 0:
                embedding = result.embeddings[0].values
                dim = len(embedding)
                dimensions[model] = dim
                logger.info(f"✅ {model}: {dim} dimensions")
            else:
                logger.error(f"❌ {model}: No embedding returned")
                
        except Exception as e:
            logger.error(f"❌ {model}: Error - {e}")
    
    logger.info("=" * 60)
    
    # Check if all dimensions are the same
    unique_dims = set(dimensions.values())
    
    if len(unique_dims) == 1:
        dim = list(unique_dims)[0]
        logger.info(f"✅ All models return the same dimension: {dim}")
        return dim
    else:
        logger.warning(f"⚠️  Models return different dimensions: {dimensions}")
        logger.warning("This may cause issues with Neo4j vector index!")
        return None

if __name__ == "__main__":
    test_dimensions()
