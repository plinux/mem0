import json
from unittest.mock import Mock, patch

import pytest

from mem0.configs.base import MemoryConfig
from mem0.utils.factory import VectorStoreFactory
from mem0.vector_stores.mysql_vector import MySQLVector, OutputData


@pytest.fixture
def mock_connection_pool():
    pool = Mock()
    conn = Mock()
    cursor = Mock()

    cursor.fetchall = Mock(return_value=[])
    cursor.fetchone = Mock(return_value=None)
    cursor.execute = Mock()
    cursor.executemany = Mock()
    cursor.close = Mock()

    conn.cursor = Mock(return_value=cursor)
    conn.commit = Mock()
    conn.rollback = Mock()
    conn.close = Mock()

    pool.connection = Mock(return_value=conn)
    pool.close = Mock()
    return pool


@pytest.fixture
def mysql_vector_instance(mock_connection_pool):
    with patch("mem0.vector_stores.mysql_vector.PooledDB") as mock_pooled_db:
        mock_pooled_db.return_value = mock_connection_pool
        instance = MySQLVector(
            host="localhost",
            port=3306,
            user="testuser",
            password="testpass",
            database="testdb",
            collection_name="test_collection",
            embedding_model_dims=3,
            ssl_disabled=True,
        )
        instance.connection_pool = mock_connection_pool
        return instance


def test_mysql_vector_config_registration():
    config = MemoryConfig(
        vector_store={
            "provider": "mysql_vector",
            "config": {
                "host": "localhost",
                "port": 3306,
                "user": "testuser",
                "password": "testpass",
                "database": "testdb",
                "collection_name": "test_collection",
                "embedding_model_dims": 3,
            },
        }
    )

    assert config.vector_store.provider == "mysql_vector"
    assert config.vector_store.config.metric == "cosine"


def test_mysql_vector_factory_registration(mock_connection_pool):
    with patch("mem0.vector_stores.mysql_vector.PooledDB") as mock_pooled_db:
        mock_pooled_db.return_value = mock_connection_pool
        instance = VectorStoreFactory.create(
            "mysql_vector",
            {
                "host": "localhost",
                "port": 3306,
                "user": "testuser",
                "password": "testpass",
                "database": "testdb",
                "collection_name": "test_collection",
                "embedding_model_dims": 3,
                "ssl_disabled": True,
            },
        )
        assert isinstance(instance, MySQLVector)


def test_create_col(mysql_vector_instance):
    mysql_vector_instance.create_col(name="new_collection", vector_size=256, distance="cosine")

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.execute.called


def test_insert(mysql_vector_instance):
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    payloads = [{"data": "test1", "user_id": "u1"}, {"data": "test2", "user_id": "u1"}]
    ids = ["id1", "id2"]

    mysql_vector_instance.insert(vectors=vectors, payloads=payloads, ids=ids)

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.executemany.called


def test_search(mysql_vector_instance):
    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    cursor.fetchall = Mock(
        return_value=[
            {"id": "id1", "distance": 0.1, "payload": json.dumps({"data": "test1", "user_id": "u1"})},
            {"id": "id2", "distance": 0.2, "payload": json.dumps({"data": "test2", "user_id": "u1"})},
        ]
    )

    results = mysql_vector_instance.search(
        query="test",
        vectors=[0.2, 0.3, 0.4],
        top_k=2,
        filters={"user_id": "u1"},
    )

    assert isinstance(results, list)
    assert len(results) == 2
    assert isinstance(results[0], OutputData)
    assert cursor.execute.called


def test_delete(mysql_vector_instance):
    mysql_vector_instance.delete(vector_id="test_id")

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.execute.called


def test_update(mysql_vector_instance):
    mysql_vector_instance.update(
        vector_id="test_id",
        vector=[0.7, 0.8, 0.9],
        payload={"data": "updated", "user_id": "u1"},
    )

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.execute.called


def test_get(mysql_vector_instance):
    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    cursor.fetchone = Mock(return_value={"id": "test_id", "payload": json.dumps({"data": "test"})})

    result = mysql_vector_instance.get(vector_id="test_id")

    assert isinstance(result, OutputData)
    assert result.id == "test_id"


def test_list_cols(mysql_vector_instance):
    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    cursor.fetchall = Mock(return_value=[{"Tables_in_testdb": "collection1"}, {"Tables_in_testdb": "collection2"}])

    collections = mysql_vector_instance.list_cols()

    assert collections == ["collection1", "collection2"]


def test_delete_col(mysql_vector_instance):
    mysql_vector_instance.delete_col()

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.execute.called


def test_col_info(mysql_vector_instance):
    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    cursor.fetchone = Mock(return_value={"name": "test_collection", "row_count": 100, "size_mb": 1.5})

    info = mysql_vector_instance.col_info()

    assert info["name"] == "test_collection"
    assert info["count"] == 100


def test_list(mysql_vector_instance):
    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    cursor.fetchall = Mock(return_value=[{"id": "id1", "payload": json.dumps({"data": "test1"})}])

    results = mysql_vector_instance.list(filters={"user_id": "u1"}, top_k=10)

    assert isinstance(results, list)
    assert len(results[0]) == 1


def test_reset(mysql_vector_instance):
    mysql_vector_instance.reset()

    conn = mysql_vector_instance.connection_pool.connection()
    cursor = conn.cursor()
    assert cursor.execute.call_count >= 2
