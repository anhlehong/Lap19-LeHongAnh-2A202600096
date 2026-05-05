"""Test if OpenAI API key is valid"""
import requests
from src.config import OPENAI_API_KEY

def test_api_key():
    """Test API key by listing models"""
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}"
    }
    
    print("Testing OpenAI API key...")
    print(f"Key: {OPENAI_API_KEY[:20]}...")
    
    try:
        response = requests.get(
            "https://api.openai.com/v1/models",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            models = response.json()
            print(f"✅ API key is valid!")
            print(f"✅ Found {len(models.get('data', []))} models")
            
            # Check if gpt-5-nano exists
            model_ids = [m['id'] for m in models.get('data', [])]
            if any('gpt-5-nano' in mid for mid in model_ids):
                print("✅ gpt-5-nano model found!")
            else:
                print("⚠️  gpt-5-nano not in model list")
                print("Available gpt-5 models:")
                for mid in model_ids:
                    if 'gpt-5' in mid:
                        print(f"  - {mid}")
        else:
            print(f"❌ API key invalid: {response.status_code}")
            print(f"Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api_key()
