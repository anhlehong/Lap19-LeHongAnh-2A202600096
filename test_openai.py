"""Test OpenAI API with gpt-5-nano model"""
import logging
from openai import OpenAI
from src.config import OPENAI_API_KEY, OPENAI_MODEL_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_openai_api():
    """Test OpenAI API connection and model"""
    logger.info("Testing OpenAI API...")
    logger.info(f"Model: {OPENAI_MODEL_NAME}")
    logger.info("=" * 60)
    
    try:
        # Initialize client
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Test 1: Simple completion
        logger.info("\nTest 1: Simple completion")
        response = client.chat.completions.create(
            model=OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say 'Hello, World!' in one sentence."}
            ]
            # Note: gpt-5-nano only supports temperature=1 (default), so we don't set it
        )
        
        logger.info(f"✅ Response: {response.choices[0].message.content}")
        logger.info(f"✅ Model used: {response.model}")
        logger.info(f"✅ Tokens: {response.usage.total_tokens} (prompt: {response.usage.prompt_tokens}, completion: {response.usage.completion_tokens})")
        
        # Test 2: Entity extraction (like in our indexer)
        logger.info("\nTest 2: Entity extraction")
        text = "OpenAI was founded by Sam Altman and Elon Musk in 2015."
        
        response = client.chat.completions.create(
            model=OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": "Extract entities from text and return as JSON."},
                {"role": "user", "content": f"Extract entities from: {text}"}
            ]
            # Note: gpt-5-nano only supports temperature=1 (default)
        )
        
        logger.info(f"✅ Response: {response.choices[0].message.content}")
        logger.info(f"✅ Tokens: {response.usage.total_tokens}")
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ All tests passed! OpenAI API is working correctly.")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    test_openai_api()
