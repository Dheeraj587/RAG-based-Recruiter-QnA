from dotenv import load_dotenv
import os

load_dotenv()

google_api_key = os.getenv("GEMINI_API_KEY")
llm_model = os.getenv("LLM_MODEL")
database_url = os.getenv("DATABASE_URL")

print(llm_model)
print(database_url)