import sys
from types import ModuleType

from rag.vector_store import VectorStore


def test_memory_mode_uses_ephemeral_chroma_client(monkeypatch):
    calls = []

    class FakeCollection:
        def count(self):
            return 0

    class FakeClient:
        def get_or_create_collection(self, **kwargs):
            calls.append(("collection", kwargs))
            return FakeCollection()

    chromadb = ModuleType("chromadb")
    chromadb.EphemeralClient = lambda **kwargs: (calls.append(("ephemeral", kwargs)) or FakeClient())
    chromadb.PersistentClient = lambda **kwargs: (_ for _ in ()).throw(AssertionError("persistent store used"))
    config = ModuleType("chromadb.config")
    config.Settings = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", config)

    store = VectorStore(persist_directory=":memory:")

    assert store.collection is not None
    assert calls[0][0] == "ephemeral"
