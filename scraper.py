import requests
from bs4 import BeautifulSoup

SECE_URL = "https://sece.ac.in/"

EXTRA_PATHS = [
    "about", "academics", "admissions", "departments",
    "placements", "contact", "facilities"
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def scrape_page(url):
    try:
        res = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(res.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)
    except Exception as e:
        print(f"Skipped {url}: {e}")
        return ""

def scrape_sece():
    texts = []
    print("Scraping homepage...")
    texts.append(scrape_page(SECE_URL))

    for path in EXTRA_PATHS:
        url = SECE_URL.rstrip("/") + "/" + path
        print(f"Scraping {url}...")
        texts.append(scrape_page(url))

    combined = "\n\n".join(t for t in texts if t)
    with open("sece_content.txt", "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"Saved {len(combined)} characters to sece_content.txt")
    return combined

if __name__ == "__main__":
    scrape_sece()
