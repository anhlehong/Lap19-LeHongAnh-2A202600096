from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Danh sách model hỗ trợ embedding:")
# Lấy danh sách tất cả các model
for model in client.models.list():
    # Trong SDK mới, chúng ta kiểm tra 'supported_actions'
    if 'embedContent' in model.supported_actions or 'batchEmbedContents' in model.supported_actions:
        print(f" - {model.name}")