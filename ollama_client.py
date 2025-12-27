import requests
OLLAMA_URL = "http://localhost:11434/api/generate"

def generate_text(prompt,model="mistral",temperature=0.7):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "model",
            "prompt": prompt,
            "stream": False,
            "temperature":temperature,
        },
        timeout=120
    )
    response.raise_for_status()
    return response.json()["response"]