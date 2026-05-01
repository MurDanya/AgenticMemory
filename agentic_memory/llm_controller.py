from typing import Dict, Optional, Literal, Any
import os
import json
from abc import ABC, abstractmethod
from litellm import completion
import subprocess
import requests

class BaseLLMController(ABC):
    @abstractmethod
    def get_completion(self, prompt: str) -> str:
        """Get completion from LLM"""
        pass

class OpenAIController(BaseLLMController):
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        try:
            from openai import OpenAI
            self.model = model
            if api_key is None:
                api_key = os.getenv('OPENAI_API_KEY')
            if api_key is None:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            self.client = OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")
    
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            max_tokens=1000
        )
        return response.choices[0].message.content

class OllamaController(BaseLLMController):
    def __init__(self, model: str = "llama2"):
        from ollama import chat
        self.model = model
    
    def _generate_empty_value(self, schema_type: str, schema_items: dict = None) -> Any:
        if schema_type == "array":
            return []
        elif schema_type == "string":
            return ""
        elif schema_type == "object":
            return {}
        elif schema_type == "number":
            return 0
        elif schema_type == "boolean":
            return False
        return None

    def _generate_empty_response(self, response_format: dict) -> dict:
        if "json_schema" not in response_format:
            return {}
            
        schema = response_format["json_schema"]["schema"]
        result = {}
        
        if "properties" in schema:
            for prop_name, prop_schema in schema["properties"].items():
                result[prop_name] = self._generate_empty_value(prop_schema["type"], 
                                                            prop_schema.get("items"))
        
        return result

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        try:
            response = completion(
                model="ollama_chat/{}".format(self.model),
                messages=[
                    {"role": "system", "content": "You must respond with a JSON object."},
                    {"role": "user", "content": prompt}
                ],
                response_format=response_format,
            )
            return response.choices[0].message.content
        except Exception as e:
            empty_response = self._generate_empty_response(response_format)
            return json.dumps(empty_response)

class ElizaController(BaseLLMController):
    def __init__(
        self,
        model: str = "gpt-4.1",
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        handle: Optional[str] = "/openai/v1/chat/completions",
    ):
        """Initialize Eliza controller with OAuth token.
        
        Args:
            model: Model name to use (default: gpt-4.1)
            client_id: Yandex OAuth client ID (optional, will use env var if not provided)
            client_secret: Yandex OAuth client secret (optional, will use env var if not provided)
        """
        self.model = model
        self.url = "https://api.eliza.yandex.net" + handle
        
        # Get client credentials
        if client_id is None:
            client_id = os.getenv("ELIZA_CLIENT_ID")
        if client_secret is None:
            client_secret = os.getenv("ELIZA_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise ValueError(
                "Eliza credentials not found. Set ELIZA_CLIENT_ID and ELIZA_CLIENT_SECRET "
                "environment variables (or pass client_id/client_secret)."
            )
        
        # Fetch OAuth token
        try:
            result = subprocess.run([
                'ya',
                'tool',
                'fetch-token',
                '-client-id',
                client_id,
                '-client-secret',
                client_secret
            ], capture_output=True, text=True, check=True)
            
            self.token = result.stdout.strip()
            if not self.token:
                raise ValueError("Failed to fetch Eliza OAuth token: empty response")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to fetch Eliza OAuth token: {e.stderr}")
        except FileNotFoundError:
            raise RuntimeError("'ya' tool not found. Please install Yandex CLI tools.")
    
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        """Get completion from Eliza API.
        
        Args:
            prompt: The user prompt
            response_format: Response format specification (note: Eliza may not fully support all formats)
            temperature: Temperature for generation
            
        Returns:
            String response from the API
        """
        headers = {
            "authorization": f"OAuth {self.token}",
            "content-type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature
        }
        
        # Add response_format if supported
        if response_format:
            payload["response_format"] = response_format
        
        try:
            response = requests.post(self.url, json=payload, headers=headers, timeout=120)
            response.raise_for_status()
            
            result = response.json()
            
            # Eliza API wraps the OpenAI-compatible response in a 'response' key
            # and adds metadata like 'key', 'attempt_count', 'cost', 'stats', etc.
            if "response" in result:
                # Extract from wrapped format
                openai_response = result["response"]
                if "choices" in openai_response and len(openai_response["choices"]) > 0:
                    return openai_response["choices"][0]["message"]["content"]
            elif "choices" in result and len(result["choices"]) > 0:
                # Fallback: direct OpenAI format (in case API changes)
                return result["choices"][0]["message"]["content"]
            
            raise ValueError(f"Unexpected response format from Eliza API: {result}")
                
        except requests.exceptions.HTTPError as e:
            resp = getattr(e, "response", None)
            status = getattr(resp, "status_code", None)
            reason = getattr(resp, "reason", None)
            url = getattr(resp, "url", self.url)
            body: str = ""
            if resp is not None:
                try:
                    body = json.dumps(resp.json(), ensure_ascii=False)
                except Exception:
                    try:
                        body = resp.text
                    except Exception:
                        body = ""

            payload_summary: Dict[str, Any] = {
                "model": payload.get("model"),
                "temperature": payload.get("temperature"),
            }
            if "response_format" in payload:
                payload_summary["response_format"] = payload.get("response_format")
            payload_summary["messages"] = [
                {"role": m.get("role"), "content_len": len(m.get("content") or "")}
                for m in (payload.get("messages") or [])
                if isinstance(m, dict)
            ]

            raise RuntimeError(
                "Error calling Eliza API.\n"
                f"HTTP status: {status} {reason}\n"
                f"URL: {url}\n"
                f"Response body: {body}\n"
                f"Request payload (sanitized): {json.dumps(payload_summary, ensure_ascii=False)}"
            ) from e
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Error calling Eliza API: {e!r}") from e

class LLMController:
    """LLM-based controller for memory metadata generation"""
    def __init__(self, 
                 backend: Literal["openai", "ollama", "eliza"] = "openai",
                 model: str = "gpt-4", 
                 api_key: Optional[str] = None,
                 eliza_client_id: Optional[str] = None,
                 eliza_client_secret: Optional[str] = None,
                 eliza_handle: Optional[str] = None):
        if backend == "openai":
            self.llm = OpenAIController(model, api_key)
        elif backend == "ollama":
            self.llm = OllamaController(model)
        elif backend == "eliza":
            self.llm = ElizaController(model, client_id=eliza_client_id, client_secret=eliza_client_secret, handle=eliza_handle)
        else:
            raise ValueError("Backend must be one of: 'openai', 'ollama', 'eliza'")
            
    def get_completion(self, prompt: str, response_format: dict = None, temperature: float = 0.7) -> str:
        return self.llm.get_completion(prompt, response_format, temperature)
