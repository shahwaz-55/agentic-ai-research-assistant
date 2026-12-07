
import time

from google import genai
from google.genai import errors

from app.config import settings


def generate_text(prompt: str) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to backend/.env."
        )

    client = genai.Client(api_key=settings.gemini_api_key)

    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
            )

            return response.text or "The model returned an empty response."

        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)

            if status_code not in (429, 500, 502, 503, 504):
                raise

            if attempt == max_attempts - 1:
                raise

            wait_seconds = 2 ** (attempt + 1)

            print(
                f"Gemini API temporarily unavailable. "
                f"Retrying in {wait_seconds} seconds "
                f"({attempt + 1}/{max_attempts - 1})..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("Gemini API request failed after retries.")
