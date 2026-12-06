import httpx
from app.config import settings

url = settings.qdrant_url.rstrip("/") + "/collections"

headers = {
    "api-key": settings.qdrant_api_key
}

try:
    response = httpx.get(
        url,
        headers=headers,
        timeout=30
    )

    print("Status:", response.status_code)
    print("Response:", response.json())

except Exception as e:
    print("Connection failed:", e)