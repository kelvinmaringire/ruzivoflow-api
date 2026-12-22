import os

from dotenv import load_dotenv
from google import genai

# Finds the .env file by searching upwards from this file's folder.
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(model=model, contents="hi!")
print(response.text)
