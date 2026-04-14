from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MySQLVectorConfig(BaseModel):
    """Configuration for the MySQL vector store."""

    host: str = Field(..., description="MySQL server host")
    port: int = Field(3306, description="MySQL server port")
    user: str = Field(..., description="Database user")
    password: Optional[str] = Field(None, description="Database password")
    database: str = Field(..., description="Database name")
    collection_name: str = Field("mem0", description="Collection/table name")
    embedding_model_dims: int = Field(1536, description="Dimensions of the embedding model")
    metric: str = Field("cosine", description="Vector distance metric")
    index_provider: str = Field("HNSWLIB", description="MySQL vector index provider")
    index_mode: str = Field("MEMORY", description="MySQL vector index mode")
    index_m: int = Field(16, description="HNSW M parameter")
    ssl_ca: Optional[str] = Field(None, description="Path to SSL CA certificate")
    ssl_disabled: bool = Field(False, description="Disable SSL connection")
    minconn: int = Field(1, description="Minimum number of connections in the pool")
    maxconn: int = Field(5, description="Maximum number of connections in the pool")
    connection_pool: Optional[Any] = Field(
        None,
        description="Pre-configured connection pool object (overrides other connection parameters)",
    )

    @model_validator(mode="before")
    @classmethod
    def check_required_fields(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        if values.get("connection_pool") is not None:
            return values

        required_fields = ["host", "user", "database"]
        missing_fields = [field for field in required_fields if not values.get(field)]
        if missing_fields:
            raise ValueError(
                f"Missing required fields: {', '.join(missing_fields)}. "
                "These fields are required when not using a pre-configured connection_pool."
            )

        if values.get("password") is None:
            raise ValueError("Field 'password' is required when not using a pre-configured connection_pool")

        return values

    @model_validator(mode="before")
    @classmethod
    def validate_extra_fields(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        allowed_fields = set(cls.model_fields.keys())
        input_fields = set(values.keys())
        extra_fields = input_fields - allowed_fields

        if extra_fields:
            raise ValueError(
                f"Extra fields not allowed: {', '.join(extra_fields)}. "
                f"Please input only the following fields: {', '.join(sorted(allowed_fields))}"
            )

        return values

    @model_validator(mode="after")
    def validate_metric(self) -> "MySQLVectorConfig":
        allowed_metrics = {"cosine", "euclidean"}
        metric = self.metric.lower()
        if metric not in allowed_metrics:
            raise ValueError(f"Unsupported metric '{self.metric}'. Allowed values: {', '.join(sorted(allowed_metrics))}")
        self.metric = metric
        self.index_provider = self.index_provider.upper()
        self.index_mode = self.index_mode.upper()
        return self

    model_config = ConfigDict(arbitrary_types_allowed=True)
