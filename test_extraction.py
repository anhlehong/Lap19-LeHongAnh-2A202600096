"""Test entity extraction directly"""
import logging
from openai import OpenAI
from src.config import OPENAI_API_KEY, OPENAI_MODEL_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_extraction():
    """Test entity extraction"""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    # Test with SHORT text first
    text = "OpenAI was founded by Sam Altman in 2015."
    
    logger.info("Testing entity extraction with SHORT text...")
    logger.info(f"Text: {text}")
    
    try:
        logger.info("Sending request...")
        response = client.chat.completions.create(
            model=OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": "Extract entities. Return JSON."},
                {"role": "user", "content": text}
            ],
            timeout=30
        )
        
        logger.info(f"✅ Response received")
        logger.info(f"✅ Content: {response.choices[0].message.content}")
        logger.info(f"✅ Tokens: {response.usage.total_tokens}")
        
    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)

if __name__ == "__main__":
    test_extraction()
