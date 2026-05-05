"""Gemini Embeddings wrapper with rate limiting"""
import time
import logging
from typing import List
from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL, GEMINI_MAX_REQUESTS_PER_MINUTE, EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)


class GeminiEmbeddings:
    """
    Wrapper for Google Gemini Embeddings with:
    - Single model (models/gemini-embedding-2)
    - Rate limiting (90 requests per minute for safety)
    - Automatic waiting when limit is reached
    - Reduced dimensionality to fit Neo4j constraints
    """

    def __init__(self):
        """Initialize Gemini API"""
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables")

        # Initialize client
        self.client = genai.Client(api_key=GEMINI_API_KEY)

        # Single model
        self.model = GEMINI_EMBEDDING_MODEL
        self.output_dim = EMBEDDING_DIMENSION

        # Rate limiting
        self.max_requests_per_minute = GEMINI_MAX_REQUESTS_PER_MINUTE
        self.request_count = 0
        self.window_start_time = time.time()

        logger.info(f"Gemini Embeddings initialized with model: {self.model}")
        logger.info(f"Output dimensionality: {self.output_dim}")
        logger.info(
            f"Rate limit: {self.max_requests_per_minute} requests/minute")

    def _check_rate_limit(self):
        """Check and enforce rate limiting"""
        current_time = time.time()
        time_since_window_start = current_time - self.window_start_time

        # Reset counter if more than 60 seconds have passed
        if time_since_window_start >= 60:
            self.request_count = 0
            self.window_start_time = current_time
            logger.debug(f"Rate limit counter reset")
            return

        # If we've hit the limit, wait until the minute is up
        if self.request_count >= self.max_requests_per_minute:
            wait_time = 60 - time_since_window_start
            if wait_time > 0:
                logger.warning(
                    f"Rate limit reached ({self.request_count}/{self.max_requests_per_minute}). Waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
                # Reset after waiting
                self.request_count = 0
                self.window_start_time = time.time()

    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single text query

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding vector
        """
        self._check_rate_limit()

        try:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
                config={
                    "output_dimensionality": self.output_dim
                }
            )

            self.request_count += 1

            if self.request_count % 10 == 0:
                logger.debug(
                    f"Embedded {self.request_count} queries ({self.request_count}/{self.max_requests_per_minute} in current window)")

            # Extract embedding from response
            if hasattr(result, 'embeddings') and len(result.embeddings) > 0:
                return result.embeddings[0].values
            else:
                raise ValueError(f"No embedding returned from {self.model}")

        except Exception as e:
            logger.error(f"Error embedding with {self.model}: {e}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents in batches to respect API limits
        """
        if not texts:
            return []

        all_embeddings = []
        batch_size = 90

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            self._check_rate_limit()

            try:
                # Batch embedding
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=batch_texts,
                    config={
                        "output_dimensionality": self.output_dim
                    }
                )

                self.request_count += 1
                logger.info(
                    f"Batched embedding for {len(batch_texts)} documents (offset {i}/{len(texts)})")

                if hasattr(result, 'embeddings'):
                    all_embeddings.extend(
                        [emb.values for emb in result.embeddings])
                elif isinstance(result, list):
                    all_embeddings.extend(
                        [r.embeddings[0].values for r in result])
                else:
                    raise ValueError(
                        f"Unexpected response format from {self.model}")

            except Exception as e:
                logger.error(f"Error batch embedding with {self.model}: {e}")
                raise

        return all_embeddings

    def get_stats(self) -> dict:
        """Get current usage statistics"""
        return {
            "model": self.model,
            "requests": self.request_count,
            "max_per_minute": self.max_requests_per_minute,
            "output_dimensionality": self.output_dim
        }
