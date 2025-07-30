import os
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings"""
    
    # API Keys
    serpapi_key: Optional[str] = os.getenv("SERPAPI_KEY")
    tavily_key: Optional[str] = os.getenv("TAVILY_KEY")
    brave_key: Optional[str] = os.getenv("BRAVE_KEY")
    perplexity_key: Optional[str] = os.getenv("PERPLEXITY_KEY")
    openai_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    
    # Application Settings
    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    database_path: Path = Path(os.getenv("DATABASE_PATH", "./data/"))
    
    # Quality Criteria Defaults
    min_relevance_score: float = 0.7
    max_age_days: int = 30
    min_diversity_sources: int = 3
    language_requirements: List[str] = ["en"]
    
    # Monitoring Thresholds
    min_quality_score: float = float(os.getenv("MIN_QUALITY_SCORE", "0.5"))
    min_diversity_score: float = float(os.getenv("MIN_DIVERSITY_SCORE", "0.4"))
    max_response_time_ms: int = int(os.getenv("MAX_RESPONSE_TIME_MS", "5000"))
    
    # Alert Settings
    alert_email: Optional[str] = os.getenv("ALERT_EMAIL")
    slack_webhook: Optional[str] = os.getenv("SLACK_WEBHOOK")
    
    @property
    def api_keys(self) -> Dict[str, str]:
        """Get all configured API keys"""
        keys = {}
        if self.serpapi_key:
            keys["serpapi"] = self.serpapi_key
        if self.tavily_key:
            keys["tavily"] = self.tavily_key
        if self.brave_key:
            keys["brave"] = self.brave_key
        if self.perplexity_key:
            keys["perplexity"] = self.perplexity_key
        return keys
    
    @property
    def metrics_db_path(self) -> str:
        """Path to metrics database"""
        return str(self.database_path / "search_quality_metrics.db")
    
    @property
    def validation_db_path(self) -> str:
        """Path to validation database"""
        return str(self.database_path / "validation_feedback.db")
    
    class Config:
        env_file = ".env"

# Create global settings instance
settings = Settings()