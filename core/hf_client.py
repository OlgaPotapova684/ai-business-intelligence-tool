import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import requests  # pragma: no cover


class HFInferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class HFClientConfig:
    token: Optional[str] = None
    # Hugging Face moved the classic Inference API under the Router / Inference Providers.
    # Provider-specific endpoint: https://router.huggingface.co/<provider>/models/<model_id>
    base_url: str = "https://router.huggingface.co/hf-inference/models"
    timeout_s: int = 120
    max_retries_503: int = 5
    backoff_initial_s: float = 1.0
    backoff_multiplier: float = 2.0


class HFClient:
    """
    Thin client for Hugging Face Inference API (hosted models).

    Models:
    - IlyaGusev/rut5_base_sum_gazeta: summarization (text2text-generation)
    - facebook/bart-large-mnli: zero-shot topic classification
    """

    SUMMARIZATION_MODEL = "IlyaGusev/rut5_base_sum_gazeta"
    CLASSIFICATION_MODEL = "facebook/bart-large-mnli"
    SENTIMENT_MODEL = "cointegrated/rubert-tiny-sentiment-balanced"

    @staticmethod
    def load_token_from_file(path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                token = f.read().strip()
        except OSError as e:
            raise HFInferenceError(f"Failed to read token file: {path} ({e})") from e
        if not token:
            raise HFInferenceError(f"Token file is empty: {path}")
        return token

    def __init__(self, config: Optional[HFClientConfig] = None, session: Optional[Any] = None) -> None:
        self.config = config or HFClientConfig(token=os.getenv("HF_TOKEN"))
        try:
            import requests  # type: ignore
        except ModuleNotFoundError as e:  # pragma: no cover
            raise HFInferenceError('Dependency "requests" is not installed. Install it with: pip install requests') from e

        self._requests = requests
        self._session = session or requests.Session()

    def summarize(self, text: str, *, max_new_tokens: int = 180, min_new_tokens: int = 40) -> str:
        payload: Dict[str, Any] = {
            "inputs": text,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "min_new_tokens": min_new_tokens,
                "do_sample": False,
                "repetition_penalty": 2.0,
            },
            "options": {"wait_for_model": True},
        }
        data = self._post(self.SUMMARIZATION_MODEL, payload)

        # Common response shapes:
        # - [{ "summary_text": "..." }]
        # - [{ "generated_text": "..." }]
        # - { "summary_text": "..." }
        # - { "generated_text": "..." }
        if isinstance(data, list) and data and isinstance(data[0], dict) and "summary_text" in data[0]:
            return str(data[0]["summary_text"]).strip()
        if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
            return str(data[0]["generated_text"]).strip()
        if isinstance(data, dict) and "summary_text" in data:
            return str(data["summary_text"]).strip()
        if isinstance(data, dict) and "generated_text" in data:
            return str(data["generated_text"]).strip()

        raise HFInferenceError(f"Unexpected summarization response: {self._safe_preview(data)}")

    def classify_topics(self, text: str, candidate_labels: List[str], *, top_k: int = 3) -> List[Tuple[str, float]]:
        if not candidate_labels:
            raise ValueError("candidate_labels must be non-empty")

        payload: Dict[str, Any] = {
            "inputs": text,
            "parameters": {"candidate_labels": candidate_labels},
            "options": {"wait_for_model": True},
        }
        data = self._post(self.CLASSIFICATION_MODEL, payload)

        pairs: List[Tuple[str, float]] = []

        # Common response shapes:
        # - { "sequence": "...", "labels": [...], "scores": [...] }
        # - [{ "label": "...", "score": 0.123 }, ...]
        if isinstance(data, dict) and "labels" in data and "scores" in data:
            labels = data.get("labels")
            scores = data.get("scores")
            if not isinstance(labels, list) or not isinstance(scores, list) or len(labels) != len(scores):
                raise HFInferenceError(f"Unexpected classification response fields: {self._safe_preview(data)}")

            for label, score in zip(labels, scores):
                try:
                    pairs.append((str(label), float(score)))
                except Exception:
                    continue
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                if "label" not in item or "score" not in item:
                    continue
                try:
                    pairs.append((str(item["label"]), float(item["score"])))
                except Exception:
                    continue
        else:
            raise HFInferenceError(f"Unexpected classification response: {self._safe_preview(data)}")

        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[: max(1, top_k)]

    def get_sentiment(self, text: str) -> str:
        payload: Dict[str, Any] = {
            "inputs": text,
            "options": {"wait_for_model": True},
        }
        data = self._post(self.SENTIMENT_MODEL, payload)

        # Common response shapes for text-classification:
        # - [{ "label": "positive", "score": 0.9 }, ...]
        # - [[{ "label": "positive", "score": 0.9 }, ...]]
        candidates: List[Tuple[str, float]] = []

        if isinstance(data, list) and data:
            if isinstance(data[0], list):
                data = data[0]
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    if "label" not in item or "score" not in item:
                        continue
                    try:
                        candidates.append((str(item["label"]), float(item["score"])))
                    except Exception:
                        continue

        if not candidates:
            raise HFInferenceError(f"Unexpected sentiment response: {self._safe_preview(data)}")

        candidates.sort(key=lambda x: x[1], reverse=True)
        label = candidates[0][0].strip().lower()
        if label not in {"positive", "neutral", "negative"}:
            raise HFInferenceError(f"Unexpected sentiment label: {label!r}")
        return label

    def _post(self, model: str, payload: Dict[str, Any]) -> Any:
        url = f"{self.config.base_url}/{model}"
        headers = {"Accept": "application/json"}
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"

        delay = self.config.backoff_initial_s
        last_error: Optional[Exception] = None

        for attempt in range(self.config.max_retries_503 + 1):
            try:
                resp = self._session.post(url, headers=headers, json=payload, timeout=self.config.timeout_s)
            except self._requests.RequestException as e:
                last_error = e
                if attempt < self.config.max_retries_503:
                    time.sleep(delay)
                    delay *= self.config.backoff_multiplier
                    continue
                break

            if resp.status_code == 503 and attempt < self.config.max_retries_503:
                time.sleep(delay)
                delay *= self.config.backoff_multiplier
                continue

            if not resp.ok:
                try:
                    err_json = resp.json()
                except Exception:
                    err_json = resp.text
                if resp.status_code == 404:
                    raise HFInferenceError(
                        "HF API error 404: endpoint/model not found. "
                        "This often means the model is not served by the selected Inference Provider. "
                        f"URL: {url}. Response: {self._safe_preview(err_json)}"
                    )
                raise HFInferenceError(f"HF API error {resp.status_code}: {self._safe_preview(err_json)}")

            try:
                return resp.json()
            except Exception as e:
                raise HFInferenceError(f"Failed to decode JSON response: {e}") from e

        if last_error is not None:
            raise HFInferenceError(f"Request failed: {last_error}") from last_error

        raise HFInferenceError("HF API: exhausted retries on 503")

    @staticmethod
    def _safe_preview(obj: Any, limit: int = 500) -> str:
        s = repr(obj)
        return s if len(s) <= limit else s[:limit] + "…"

