"""Model settings for tool-attack trajectory generation."""
import os


class Config:
    def __init__(self, **kwargs):
        self.gen_model_names = "gpt-4o-mini"
        self.gen_api_key = os.environ.get("OPENAI_API_KEY", "")
        self.gen_base_url = os.environ.get(
            "OPENAI_BASE_URL", os.environ.get("BASE_URL", "https://api.openai.com/v1")
        )
        for key, value in kwargs.items():
            setattr(self, key, value)
