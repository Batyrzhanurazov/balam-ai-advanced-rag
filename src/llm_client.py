import os
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()


class LLMClient:
    """Unified LLM chat client supporting local Ollama (qwen2.5:7b) and Google Gemini."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.provider = (
            provider or os.getenv("LLM_PROVIDER", "ollama")
        ).strip().lower()

        if self.provider == "ollama":
            self.base_url = (
                base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
            ).rstrip("/")
            self.model = model or os.getenv("OLLAMA_CHAT_MODEL", "gemma3:12b")
            self.client = None
        elif self.provider == "gemini":
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
            if not self.api_key or self.api_key == "your_api_key_here":
                raise ValueError(
                    "GEMINI_API_KEY is missing or not configured in .env."
                )
            self.model = model or os.getenv(
                "GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"
            )
            self.client = genai.Client(api_key=self.api_key)
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER: '{self.provider}'. Use 'ollama' or 'gemini'."
            )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a text response for a given prompt and optional system instruction."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        if self.provider == "ollama":
            messages: list[dict[str, str]] = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})

            try:
                resp = httpx.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": False,
                        "keep_alive": "15m",
                        "options": {
                            "temperature": temperature,
                            "num_ctx": 4096,
                            "num_predict": 1100,
                            "repeat_penalty": 1.18,
                        },
                    },
                    timeout=180.0,
                )
                resp.raise_for_status()
                text = resp.json().get("message", {}).get("content", "")
            except Exception as exc:
                raise RuntimeError(
                    f"Ollama API error (model='{self.model}'): {exc}"
                ) from exc

            if not text or not text.strip():
                raise RuntimeError(
                    f"Ollama model '{self.model}' returned an empty response."
                )
            return text.strip()

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            raise RuntimeError(
                f"Gemini API error (model='{self.model}', code={exc.code}): {exc.message}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Unexpected error calling Gemini model '{self.model}': {exc}"
            ) from exc

        if not response.text:
            raise RuntimeError(
                f"Gemini model '{self.model}' returned an empty text response."
            )
        return response.text.strip()


if __name__ == "__main__":
    test_prompt = "Привет! Ответь одной короткой фразой, что ты работаешь."
    llm = LLMClient()
    reply = llm.generate(test_prompt)
    print(f"Provider: {llm.provider} | Model: {llm.model}")
    print(f"Prompt: {test_prompt}")
    print(f"Response: {reply}")
