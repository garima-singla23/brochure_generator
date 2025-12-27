import json
import requests
from scraper import fetch_website_links,fetch_website_contents
from IPython.display import Markdown, display
from urllib.parse import urljoin

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"

link_system_prompt = """
You are provided with a list of links found on a webpage.
You must decide which links are most relevant for creating
a marketing brochure about the company.

Include ONLY:
- About / Company pages
- Services / Products pages
- Careers / Jobs pages

Exclude:
- Privacy Policy
- Terms of Service
- Cookie Policy
- Login / Signup
- Email or social links

Output STRICTLY in valid JSON.
No explanations. No markdown.

JSON format:
{
  "links": [
    {"type": "about", "url": "https://example.com/about"},
    {"type": "careers", "url": "https://example.com/careers"}
  ]
}
"""

def select_relevant_links(url):
    print(f"Selecting relevant links for {url} using {MODEL}")

    all_links = fetch_website_links(url)[:40]

    prompt = f"""
SYSTEM:
{link_system_prompt}

USER:
Here are the website links:
{chr(10).join(all_links)}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "temperature": 0.0,
            "num_predict": 200
        },
        timeout=300
    )

    response.raise_for_status()
    raw_output = response.json()["response"]

    # ---- SAFE JSON EXTRACTION ----
    try:
        start = raw_output.index("{")
        end = raw_output.rindex("}") + 1
        json_text = raw_output[start:end]

        data = json.loads(json_text)
        links = data.get("links", [])

        print(f"Found {len(links)} relevant links")
        return links

    except Exception:
        print("⚠️ Failed to parse JSON")
        print(raw_output)
        return []


# if __name__ == "__main__":
    # print(select_relevant_links("https://edwarddonner.com"))


def fetch_page_and_all_relevant_links(url):
    contents = fetch_website_contents(url)
    relevant_links = select_relevant_links(url)
    result = f"## Landing Page:\n\n{contents}\n## Relevant links:\n"
    for link in relevant_links:
        result += f"\n\n### Link:{link['type']}\n"
        absolute_url = urljoin(url, link["url"])
        result += fetch_website_contents(absolute_url)
    return result

print(fetch_page_and_all_relevant_links("https://huggingface.co"))

brochure_system_prompt = """
You are a professional marketing designer.

Using the provided website content, create a visually structured brochure.

Rules:
- Use Markdown headings (##, ###)
- Group content into clear sections
- Use bullet points where appropriate
- Keep spacing clean
- Do NOT copy website text verbatim

Sections to include:
- About the Company
- What They Offer
- Community / Culture
- Careers
- Call to Action

"""
# Or uncomment the lines below for a more humorous brochure 

# brochure_system_prompt = """
# You are an assistant that analyzes the contents of several relevant pages from a company website
# and creates a short, humorous, entertaining, witty brochure about the company for prospective customers, investors and recruits.
# Respond in markdown without code blocks.
# Include details of company culture, customers and careers/jobs if you have the information.
# """


def get_brochure_user_prompt(company_name,url):
    user_prompt = f"""
You are looking at a company called: {company_name}
Here are the contents of its landing page and other relevant pages;
use this information to build a short brochure of the company in markdown without code blocks.\n\n
"""
    user_prompt += fetch_page_and_all_relevant_links(url)
    user_prompt = user_prompt[:5000]
    return user_prompt

get_brochure_user_prompt("HuggingFace", "https://huggingface.co")


def create_brochure(company_name,url):
    print(f"Generating brochure for {company_name} using {MODEL}")
    user_prompt = get_brochure_user_prompt(company_name,url)
    prompt = f"""
SYSTEM: 
{brochure_system_prompt}
USER:
{user_prompt}
"""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model":MODEL,
            "prompt":prompt,
            "stream":False,
            "temperature":0.7,
            "num_predict":600
        },
        timeout=300
    )
    response.raise_for_status()
    result = response.json()["response"]
    display(Markdown(result))

    create_brochure("HuggingFace", "https://huggingface.co")
    