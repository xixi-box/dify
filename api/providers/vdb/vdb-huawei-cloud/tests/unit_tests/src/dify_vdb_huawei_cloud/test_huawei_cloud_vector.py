import importlib
import json
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch
from urllib.parse import urlsplit

import pytest
from elasticsearch import Elasticsearch
from pydantic import ValidationError
from sqlalchemy.orm import Session
from urllib3 import HTTPConnectionPool, HTTPResponse

from core.rag.datasource.vdb.vector_factory import Vector
from core.rag.datasource.vdb.vector_integration_test_support import FakeModule
from core.rag.models.document import Document
from models.dataset import Dataset

if TYPE_CHECKING:
    from dify_vdb_huawei_cloud.huawei_cloud_vector import HuaweiCloudVectorConfig


def _build_fake_elasticsearch_modules() -> dict[str, FakeModule]:
    elasticsearch = FakeModule("elasticsearch")

    class Elasticsearch:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.index = MagicMock()
            self.exists = MagicMock(return_value=False)
            self.delete = MagicMock()
            self.search = MagicMock(return_value={"hits": {"hits": []}})
            self.indices = SimpleNamespace(
                refresh=MagicMock(), delete=MagicMock(), exists=MagicMock(return_value=False), create=MagicMock()
            )

    elasticsearch.Elasticsearch = Elasticsearch
    return {"elasticsearch": elasticsearch}


@pytest.fixture
def huawei_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    for name, module in _build_fake_elasticsearch_modules().items():
        monkeypatch.setitem(sys.modules, name, module)

    import dify_vdb_huawei_cloud.huawei_cloud_vector as module

    return importlib.reload(module)


def _config(module: ModuleType) -> "HuaweiCloudVectorConfig":
    return module.HuaweiCloudVectorConfig(hosts="http://localhost:9200", username="user", password="pass")


def test_create_ssl_context(huawei_module: ModuleType) -> None:
    ctx = huawei_module.create_ssl_context()
    assert ctx.check_hostname is False
    assert ctx.verify_mode == huawei_module.ssl.CERT_NONE


def test_huawei_config_validation_and_params(huawei_module: ModuleType) -> None:
    with pytest.raises(ValidationError, match="HOSTS is required"):
        huawei_module.HuaweiCloudVectorConfig.model_validate({"hosts": ""})

    config = _config(huawei_module)
    params = config.to_elasticsearch_params()
    assert params["hosts"] == ["http://localhost:9200"]
    assert params["basic_auth"] == ("user", "pass")

    config = huawei_module.HuaweiCloudVectorConfig(hosts="host1,host2", username=None, password=None)
    params = config.to_elasticsearch_params()
    assert "basic_auth" not in params


def test_init_get_type_and_add_texts(huawei_module: ModuleType) -> None:
    vector = huawei_module.HuaweiCloudVector("COLLECTION", _config(huawei_module))

    assert vector._collection_name == "collection"
    assert vector.get_type() == huawei_module.VectorType.HUAWEI_CLOUD

    vector._get_uuids = MagicMock(return_value=["id-1", "id-2"])
    docs = [
        Document(page_content="a", metadata={"doc_id": "id-1"}),
        Document(page_content="b", metadata={"doc_id": "id-2"}),
    ]

    ids = vector.add_texts(docs, [[0.1], [0.2]])
    assert ids == ["id-1", "id-2"]
    assert vector._client.index.call_count == 2
    vector._client.indices.refresh.assert_called_once_with(index="collection")


def test_crud_methods(huawei_module: ModuleType) -> None:
    vector = huawei_module.HuaweiCloudVector("collection", _config(huawei_module))

    vector._client.exists.return_value = True
    assert vector.text_exists("id-1") is True

    vector.delete_by_ids([])
    vector._client.delete.assert_not_called()
    vector.delete_by_ids(["id-1"])
    vector._client.delete.assert_called_once_with(index="collection", id="id-1")

    vector.delete()
    vector._client.indices.delete.assert_called_once_with(index="collection")


@pytest.mark.parametrize("field", ["annotation_id", "app_id", "doc_id"])
def test_metadata_deletion_preserves_other_annotations(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from dify_vdb_huawei_cloud import huawei_cloud_vector

    target_annotation = "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed"
    other_annotation = "7c0e2f3a-1111-4b2d-8f00-0123456789ab"
    target_app = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    other_app = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    target_ids = [target_annotation]
    if field == "app_id":
        target_ids.extend(f"{i:08x}-bbfd-4b2d-9b5d-ab8dfbbd4bed" for i in range(11))
    documents = [
        Document(
            page_content="question",
            metadata={
                "annotation_id": doc_id,
                "app_id": other_app if doc_id == other_annotation else target_app,
                "doc_id": doc_id,
            },
        )
        for doc_id in [*target_ids, other_annotation]
    ]
    indexed: dict[str, dict[str, Any]] = {}

    def matches(query: dict[str, Any], document: dict[str, Any]) -> bool:
        if "bool" in query:
            return any(matches(clause, document) for clause in query["bool"]["should"])

        (operator,) = query
        ((path, value),) = query[operator].items()
        _, name, *subfield = path.split(".")
        stored = document["metadata"].get(name)
        if stored is None:
            return False
        # doc_id is a keyword. Legacy annotation_id and app_id fields are
        # analyzed text with a keyword subfield.
        if subfield:
            return name != "doc_id" and stored == value
        if name == "doc_id":
            return stored == value
        tokens = set(stored.lower().split("-"))
        if operator == "match":
            return bool(tokens.intersection(value.lower().split("-")))
        assert operator == "term"
        return value in tokens

    def request(
        _pool: HTTPConnectionPool, method: str, url: str, *, body: bytes | None, **_kwargs: Any
    ) -> HTTPResponse:
        _, collection, endpoint, *doc_path = urlsplit(url).path.split("/")
        assert collection == "annotations"
        payload = json.loads(body) if body else {}
        response: dict[str, Any] = {}
        status = 200
        if endpoint == "_doc":
            (doc_id,) = doc_path
            if method == "PUT":
                indexed[doc_id] = payload
            elif method == "DELETE":
                del indexed[doc_id]
            else:
                assert method == "HEAD"
                status = 200 if doc_id in indexed else 404
        elif endpoint in ("_search", "_delete_by_query"):
            matched = [doc_id for doc_id, document in indexed.items() if matches(payload["query"], document)]
            if endpoint == "_search":
                response = {"hits": {"hits": [{"_id": doc_id} for doc_id in matched[: payload.get("size", 10)]]}}
            else:
                for doc_id in matched:
                    del indexed[doc_id]
                response = {"deleted": len(matched), "failures": [], "timed_out": False}
        else:
            assert endpoint == "_refresh"
        return HTTPResponse(
            body=json.dumps(response).encode() if method != "HEAD" else None,
            status=status,
            headers={"Content-Type": "application/json", "X-Elastic-Product": "Elasticsearch"},
        )

    monkeypatch.setattr(HTTPConnectionPool, "urlopen", request)
    monkeypatch.setattr(huawei_cloud_vector, "Elasticsearch", Elasticsearch)
    monkeypatch.setattr(huawei_cloud_vector.dify_config, "HUAWEI_CLOUD_HOSTS", "http://localhost:9200")
    dataset = Dataset(id=target_app)
    dataset.index_struct = json.dumps({"type": "huawei_cloud", "vector_store": {"class_prefix": "annotations"}})
    with Session() as session:
        vector = Vector(dataset, attributes=["doc_id", "annotation_id", "app_id"], session=session)
        vector._vector_processor.add_texts(documents, [[0.1]] * len(documents))

        value = target_app if field == "app_id" else target_annotation
        vector.delete_by_metadata_field(field, value)

        assert vector.text_exists(other_annotation), "Unrelated annotation was deleted"
        remaining_targets = [doc_id for doc_id in target_ids if vector.text_exists(doc_id)]
        assert len(remaining_targets) == 0, "Matching annotations were left behind"

        vector.delete_by_metadata_field(field, value)
        assert vector.text_exists(other_annotation)


def test_search_by_vector_and_full_text(huawei_module: ModuleType) -> None:
    vector = huawei_module.HuaweiCloudVector("collection", _config(huawei_module))
    vector._client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.9,
                    "_source": {
                        huawei_module.Field.CONTENT_KEY: "doc-a",
                        huawei_module.Field.VECTOR: [0.1],
                        huawei_module.Field.METADATA_KEY: {"doc_id": "1"},
                    },
                },
                {
                    "_score": 0.1,
                    "_source": {
                        huawei_module.Field.CONTENT_KEY: "doc-b",
                        huawei_module.Field.VECTOR: [0.2],
                        huawei_module.Field.METADATA_KEY: {"doc_id": "2"},
                    },
                },
            ]
        }
    }

    docs = vector.search_by_vector([0.1, 0.2], top_k=2, score_threshold=0.5)
    assert len(docs) == 1
    assert docs[0].metadata["score"] == pytest.approx(0.9)

    query_body = vector._client.search.call_args.kwargs["body"]
    assert query_body["query"]["vector"][huawei_module.Field.VECTOR]["topk"] == 2

    vector._client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_source": {
                        huawei_module.Field.CONTENT_KEY: "text-hit",
                        huawei_module.Field.VECTOR: [0.3],
                        huawei_module.Field.METADATA_KEY: {"doc_id": "3"},
                    }
                }
            ]
        }
    }
    docs = vector.search_by_full_text("hello", top_k=3)
    assert len(docs) == 1
    assert docs[0].page_content == "text-hit"


def test_search_by_vector_skips_hits_without_metadata(
    huawei_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeDocument:
        def __init__(self, page_content: str, vector: list[float], metadata: dict[str, object]) -> None:
            self.page_content = page_content
            self.vector = vector
            self.metadata = None

    monkeypatch.setattr(huawei_module, "Document", FakeDocument)

    vector = huawei_module.HuaweiCloudVector("collection", _config(huawei_module))
    vector._client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.9,
                    "_source": {
                        huawei_module.Field.CONTENT_KEY: "doc-a",
                        huawei_module.Field.VECTOR: [0.1],
                        huawei_module.Field.METADATA_KEY: {"doc_id": "1"},
                    },
                }
            ]
        }
    }

    docs = vector.search_by_vector([0.1, 0.2], top_k=1, score_threshold=0.5)

    assert docs == []


def test_create_and_create_collection_paths(huawei_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = MagicMock()
    lock.__enter__.return_value = None
    lock.__exit__.return_value = None
    monkeypatch.setattr(huawei_module.redis_client, "lock", MagicMock(return_value=lock))
    monkeypatch.setattr(huawei_module.redis_client, "set", MagicMock())

    vector = huawei_module.HuaweiCloudVector("collection", _config(huawei_module))
    vector.create_collection = MagicMock()
    vector.add_texts = MagicMock()

    docs = [Document(page_content="a", metadata={"doc_id": "1"})]
    vector.create(docs, [[0.1]])
    vector.create_collection.assert_called_once()
    vector.add_texts.assert_called_once_with(docs, [[0.1]])

    vector = huawei_module.HuaweiCloudVector("collection", _config(huawei_module))
    monkeypatch.setattr(huawei_module.redis_client, "get", MagicMock(return_value=1))
    vector.create_collection([[0.1, 0.2]], [{}])
    vector._client.indices.create.assert_not_called()

    monkeypatch.setattr(huawei_module.redis_client, "get", MagicMock(return_value=None))
    vector._client.indices.exists.return_value = False
    vector.create_collection([[0.1, 0.2]], [{}])
    vector._client.indices.create.assert_called_once()

    kwargs = vector._client.indices.create.call_args.kwargs
    mappings = kwargs["mappings"]
    assert mappings["properties"][huawei_module.Field.VECTOR]["dimension"] == 2
    assert kwargs["settings"] == {"index.vector": True}
    huawei_module.redis_client.set.assert_called_once()


def test_huawei_factory_branches(huawei_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    factory = huawei_module.HuaweiCloudVectorFactory()
    dataset_with_index = Dataset(
        id="dataset-1", index_struct=json.dumps({"vector_store": {"class_prefix": "EXISTING_COLLECTION"}})
    )
    dataset_without_index = Dataset(id="dataset-2")

    monkeypatch.setattr(huawei_module.Dataset, "gen_collection_name_by_id", lambda _id: "AUTO_COLLECTION")
    monkeypatch.setattr(huawei_module.dify_config, "HUAWEI_CLOUD_HOSTS", "http://huawei-es:9200")
    monkeypatch.setattr(huawei_module.dify_config, "HUAWEI_CLOUD_USER", "user")
    monkeypatch.setattr(huawei_module.dify_config, "HUAWEI_CLOUD_PASSWORD", "pass")

    with patch.object(huawei_module, "HuaweiCloudVector", return_value="vector") as vector_cls:
        result_1 = factory.init_vector(dataset_with_index, attributes=[], embeddings=MagicMock(), session=None)
        result_2 = factory.init_vector(dataset_without_index, attributes=[], embeddings=MagicMock(), session=None)

    assert result_1 == "vector"
    assert result_2 == "vector"
    assert vector_cls.call_args_list[0].kwargs["index_name"] == "existing_collection"
    assert vector_cls.call_args_list[1].kwargs["index_name"] == "auto_collection"
    assert dataset_without_index.index_struct is not None
