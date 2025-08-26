from google import genai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get the GEMINI_KEY from the environment
gemini_key = os.getenv("GEMINI_KEY")

# Initialize the client with the API key
client = genai.Client(api_key=gemini_key)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain how AI works in a few words"
)

print(response.text)