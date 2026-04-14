import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

try:
    import pymysql
    from dbutils.pooled_db import PooledDB
    from pymysql.cursors import DictCursor
except ImportError:
    raise ImportError(
        "MySQL vector store requires PyMySQL and DBUtils. "
        "Please install them using 'pip install pymysql dbutils'"
    )

from mem0.vector_stores.base import VectorStoreBase

logger = logging.getLogger(__name__)


class OutputData(BaseModel):
    id: Optional[str]
    score: Optional[float]
    payload: Optional[dict]


class MySQLVector(VectorStoreBase):
    _PROMOTED_COLUMNS = (
        "user_id",
        "agent_id",
        "run_id",
        "actor_id",
        "role",
        "hash",
        "attributed_to",
        "created_at",
        "updated_at",
        "text_lemmatized",
    )

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        collection_name: str,
        embedding_model_dims: int,
        metric: str = "cosine",
        index_provider: str = "HNSWLIB",
        index_mode: str = "MEMORY",
        index_m: int = 16,
        ssl_ca: Optional[str] = None,
        ssl_disabled: bool = False,
        minconn: int = 1,
        maxconn: int = 5,
        connection_pool: Optional[Any] = None,
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.collection_name = collection_name
        self.embedding_model_dims = embedding_model_dims
        self.metric = metric.lower()
        self.index_provider = index_provider.upper()
        self.index_mode = index_mode.upper()
        self.index_m = index_m
        self.ssl_ca = ssl_ca
        self.ssl_disabled = ssl_disabled
        self.connection_pool = connection_pool

        if self.connection_pool is None:
            self._setup_connection_pool(minconn, maxconn)

        collections = self.list_cols()
        if collection_name not in collections:
            self.create_col(name=collection_name, vector_size=embedding_model_dims, distance=self.metric)

    def _setup_connection_pool(self, minconn: int, maxconn: int):
        connect_kwargs: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "database": self.database,
            "charset": "utf8mb4",
            "cursorclass": DictCursor,
            "autocommit": False,
        }

        if not self.ssl_disabled:
            ssl_config = {"ssl_verify_cert": True}
            if self.ssl_ca:
                ssl_config["ssl_ca"] = self.ssl_ca
            connect_kwargs["ssl"] = ssl_config

        self.connection_pool = PooledDB(
            creator=pymysql,
            mincached=minconn,
            maxcached=maxconn,
            maxconnections=maxconn,
            blocking=True,
            **connect_kwargs,
        )

    @contextmanager
    def _get_cursor(self, commit: bool = False):
        conn = self.connection_pool.connection()
        cur = conn.cursor()
        try:
            yield cur
            if commit:
                conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(f"Database error: {exc}", exc_info=True)
            raise
        finally:
            cur.close()
            conn.close()

    def _metric_to_mysql(self, metric: str) -> str:
        mapping = {
            "cosine": "COSINE",
            "euclidean": "EUCLIDEAN",
        }
        return mapping[metric.lower()]

    def _distance_function(self) -> str:
        return f"VEC_DISTANCE_{self._metric_to_mysql(self.metric)}"

    def _vector_text(self, vector: List[float]) -> str:
        return json.dumps([float(value) for value in vector], separators=(",", ":"))

    def _serialize_payload(self, payload: Optional[Dict[str, Any]]) -> tuple[str, Dict[str, Any]]:
        payload = payload or {}
        column_values = {column: payload.get(column) for column in self._PROMOTED_COLUMNS}
        return json.dumps(payload, separators=(",", ":")), column_values

    def _deserialize_payload(self, payload: Any) -> Dict[str, Any]:
        if payload is None:
            return {}
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            return json.loads(payload)
        return dict(payload)

    def _build_field_clause(self, key: str, value: Any, params: List[Any]) -> Optional[str]:
        if value == "*":
            return None

        if key in self._PROMOTED_COLUMNS:
            field_expr = f"`{key}`"
            field_param = None
        else:
            field_expr = "JSON_UNQUOTE(JSON_EXTRACT(`payload`, %s))"
            field_param = f"$.{key}"

        def with_field_param(clause: str, extra_params: List[Any]) -> str:
            if field_param is not None:
                params.append(field_param)
            params.extend(extra_params)
            return clause

        if not isinstance(value, dict):
            return with_field_param(f"{field_expr} = %s", [str(value)])

        if "eq" in value:
            return with_field_param(f"{field_expr} = %s", [str(value["eq"])])
        if "ne" in value:
            return with_field_param(f"{field_expr} <> %s", [str(value["ne"])])
        if "gt" in value:
            return with_field_param(f"{field_expr} > %s", [str(value["gt"])])
        if "gte" in value:
            return with_field_param(f"{field_expr} >= %s", [str(value["gte"])])
        if "lt" in value:
            return with_field_param(f"{field_expr} < %s", [str(value["lt"])])
        if "lte" in value:
            return with_field_param(f"{field_expr} <= %s", [str(value["lte"])])
        if "in" in value:
            placeholders = ", ".join(["%s"] * len(value["in"]))
            return with_field_param(f"{field_expr} IN ({placeholders})", [str(item) for item in value["in"]])
        if "nin" in value:
            placeholders = ", ".join(["%s"] * len(value["nin"]))
            return with_field_param(f"{field_expr} NOT IN ({placeholders})", [str(item) for item in value["nin"]])

        raise ValueError(f"Unsupported filter for field '{key}': {value}")

    def _build_where_clause(self, filters: Optional[Dict[str, Any]]) -> tuple[str, List[Any]]:
        if not filters:
            return "", []

        params: List[Any] = []

        def build(filters_dict: Dict[str, Any]) -> Optional[str]:
            clauses: List[str] = []
            for key, value in filters_dict.items():
                if key == "$or":
                    sub_clauses = [build(item) for item in value]
                    sub_clauses = [clause for clause in sub_clauses if clause]
                    if sub_clauses:
                        clauses.append(f"({' OR '.join(sub_clauses)})")
                    continue
                if key == "$not":
                    sub_clauses = [build(item) for item in value]
                    sub_clauses = [clause for clause in sub_clauses if clause]
                    if sub_clauses:
                        clauses.append(f"NOT ({' OR '.join(sub_clauses)})")
                    continue

                clause = self._build_field_clause(key, value, params)
                if clause:
                    clauses.append(clause)

            if not clauses:
                return None
            return " AND ".join(clauses)

        clause = build(filters)
        if not clause:
            return "", params
        return f"WHERE {clause}", params

    def create_col(self, name: str = None, vector_size: int = None, distance: str = "cosine"):
        table_name = name or self.collection_name
        dims = vector_size or self.embedding_model_dims
        mysql_metric = self._metric_to_mysql(distance)

        with self._get_cursor(commit=True) as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS `{table_name}` (
                    `id` VARCHAR(255) PRIMARY KEY,
                    `vector` VECTOR({dims}) NOT NULL,
                    `payload` JSON,
                    `user_id` VARCHAR(255),
                    `agent_id` VARCHAR(255),
                    `run_id` VARCHAR(255),
                    `actor_id` VARCHAR(255),
                    `role` VARCHAR(255),
                    `hash` VARCHAR(255),
                    `attributed_to` VARCHAR(255),
                    `created_at` VARCHAR(255),
                    `updated_at` VARCHAR(255),
                    `text_lemmatized` LONGTEXT
                ) ENGINE=InnoDB
                """
            )
            try:
                cur.execute(
                    f"""
                    CREATE VECTOR INDEX ON `{table_name}`(`vector`)
                    WITH ({dims}, '{mysql_metric}', '{self.index_mode}', '{self.index_provider}')
                    """
                )
            except Exception as exc:
                logger.debug(f"Vector index creation skipped or already exists for {table_name}: {exc}")
            for column in ("user_id", "agent_id", "run_id", "hash"):
                try:
                    cur.execute(f"CREATE INDEX `idx_{table_name}_{column}` ON `{table_name}` (`{column}`)")
                except Exception:
                    pass

    def insert(self, vectors: List[List[float]], payloads: Optional[List[Dict]] = None, ids: Optional[List[str]] = None):
        logger.info(f"Inserting {len(vectors)} vectors into collection {self.collection_name}")

        payloads = payloads or [{}] * len(vectors)
        ids = ids or []
        data = []
        for idx, (vector, payload) in enumerate(zip(vectors, payloads)):
            vector_id = ids[idx] if idx < len(ids) else str(idx)
            payload_json, columns = self._serialize_payload(payload)
            data.append(
                (
                    vector_id,
                    self._vector_text(vector),
                    payload_json,
                    columns["user_id"],
                    columns["agent_id"],
                    columns["run_id"],
                    columns["actor_id"],
                    columns["role"],
                    columns["hash"],
                    columns["attributed_to"],
                    columns["created_at"],
                    columns["updated_at"],
                    columns["text_lemmatized"],
                )
            )

        with self._get_cursor(commit=True) as cur:
            cur.executemany(
                f"""
                INSERT INTO `{self.collection_name}` (
                    `id`, `vector`, `payload`, `user_id`, `agent_id`, `run_id`,
                    `actor_id`, `role`, `hash`, `attributed_to`, `created_at`,
                    `updated_at`, `text_lemmatized`
                ) VALUES (
                    %s, VEC_FROMTEXT(%s), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON DUPLICATE KEY UPDATE
                    `vector` = VALUES(`vector`),
                    `payload` = VALUES(`payload`),
                    `user_id` = VALUES(`user_id`),
                    `agent_id` = VALUES(`agent_id`),
                    `run_id` = VALUES(`run_id`),
                    `actor_id` = VALUES(`actor_id`),
                    `role` = VALUES(`role`),
                    `hash` = VALUES(`hash`),
                    `attributed_to` = VALUES(`attributed_to`),
                    `created_at` = VALUES(`created_at`),
                    `updated_at` = VALUES(`updated_at`),
                    `text_lemmatized` = VALUES(`text_lemmatized`)
                """,
                data,
            )

    def search(self, query: str, vectors: List[float], top_k: int = 5, filters: Optional[Dict] = None) -> List[OutputData]:
        where_clause, filter_params = self._build_where_clause(filters)
        distance_expr = f"{self._distance_function()}(`vector`, VEC_FROMTEXT(%s))"

        with self._get_cursor() as cur:
            cur.execute(
                f"""
                SELECT `id`, `payload`, {distance_expr} AS distance
                FROM `{self.collection_name}`
                {where_clause}
                ORDER BY distance
                LIMIT %s
                """,
                [self._vector_text(vectors), *filter_params, top_k],
            )
            results = cur.fetchall()

        output: List[OutputData] = []
        for row in results:
            distance = float(row["distance"])
            if self.metric == "cosine":
                score = 1.0 - distance
            else:
                score = 1.0 / (1.0 + distance)
            output.append(
                OutputData(
                    id=row["id"],
                    score=score,
                    payload=self._deserialize_payload(row["payload"]),
                )
            )
        return output

    def delete(self, vector_id: str):
        with self._get_cursor(commit=True) as cur:
            cur.execute(f"DELETE FROM `{self.collection_name}` WHERE `id` = %s", (vector_id,))

    def update(self, vector_id: str, vector: Optional[List[float]] = None, payload: Optional[Dict] = None):
        with self._get_cursor(commit=True) as cur:
            if vector is not None:
                cur.execute(
                    f"UPDATE `{self.collection_name}` SET `vector` = VEC_FROMTEXT(%s) WHERE `id` = %s",
                    (self._vector_text(vector), vector_id),
                )
            if payload is not None:
                payload_json, columns = self._serialize_payload(payload)
                cur.execute(
                    f"""
                    UPDATE `{self.collection_name}`
                    SET `payload` = %s,
                        `user_id` = %s,
                        `agent_id` = %s,
                        `run_id` = %s,
                        `actor_id` = %s,
                        `role` = %s,
                        `hash` = %s,
                        `attributed_to` = %s,
                        `created_at` = %s,
                        `updated_at` = %s,
                        `text_lemmatized` = %s
                    WHERE `id` = %s
                    """,
                    (
                        payload_json,
                        columns["user_id"],
                        columns["agent_id"],
                        columns["run_id"],
                        columns["actor_id"],
                        columns["role"],
                        columns["hash"],
                        columns["attributed_to"],
                        columns["created_at"],
                        columns["updated_at"],
                        columns["text_lemmatized"],
                        vector_id,
                    ),
                )

    def get(self, vector_id: str) -> Optional[OutputData]:
        with self._get_cursor() as cur:
            cur.execute(
                f"SELECT `id`, `payload` FROM `{self.collection_name}` WHERE `id` = %s",
                (vector_id,),
            )
            result = cur.fetchone()
        if not result:
            return None
        return OutputData(id=result["id"], score=None, payload=self._deserialize_payload(result["payload"]))

    def list_cols(self) -> List[str]:
        with self._get_cursor() as cur:
            cur.execute("SHOW TABLES")
            results = cur.fetchall()
        return [list(row.values())[0] for row in results]

    def delete_col(self):
        with self._get_cursor(commit=True) as cur:
            cur.execute(f"DROP TABLE IF EXISTS `{self.collection_name}`")

    def col_info(self) -> Dict[str, Any]:
        with self._get_cursor() as cur:
            cur.execute(
                """
                SELECT TABLE_NAME as name,
                       TABLE_ROWS as row_count,
                       ROUND((DATA_LENGTH + INDEX_LENGTH) / 1024 / 1024, 2) as size_mb
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (self.database, self.collection_name),
            )
            result = cur.fetchone()
        if not result:
            return {}
        return {
            "name": result["name"],
            "count": result["row_count"],
            "size": f"{result['size_mb']} MB",
        }

    def list(self, filters: Optional[Dict] = None, top_k: int = 100) -> List[List[OutputData]]:
        where_clause, filter_params = self._build_where_clause(filters)
        with self._get_cursor() as cur:
            cur.execute(
                f"""
                SELECT `id`, `payload`
                FROM `{self.collection_name}`
                {where_clause}
                LIMIT %s
                """,
                [*filter_params, top_k],
            )
            results = cur.fetchall()
        return [[OutputData(id=row["id"], score=None, payload=self._deserialize_payload(row["payload"])) for row in results]]

    def reset(self):
        logger.warning(f"Resetting index {self.collection_name}...")
        self.delete_col()
        self.create_col()

    def __del__(self):
        try:
            self.connection_pool.close()
        except Exception:
            pass
