"""ChromaDB persistent vector store with entity- and temporally-filtered dense retrieval."""

import uuid
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from src.schemas import AtomicAssertion


class NarrativeVectoreStore:
    """Indexes atomic narrative assertions and retrieves causally prior entity states."""

    def __init__(
        self,
        persist_dir: str = "./.chroma_narrative",
        collection_name: str = "world_state",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Clears the current collection for a fresh manuscript audit."""

        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _normalize_entity(name: str) -> str:
        return " ".join(name.strip().lower().split())

    def index_assertions(
        self, assertions: list[AtomicAssertion], chapter_idx: int, scene_idx: int
    ) -> int:
        """Embeds and stores extracted atomic assertions with temporal metadata.

        Returns:
            Number of assertions indexed.
        """

        if not assertions:
            return 0

        ids = [str(uuid.uuid4()) for _ in assertions]
        documents = [a.assertion for a in assertions]
        metadatas = [
            {
                "entity_name": self._normalize_entity(a.entity_name),
                "display_entity": a.entity_name.strip(),
                "category": a.category.value,
                "chapter_index": int(chapter_idx),
                "scene_index": int(scene_idx),
                "is_state_change": bool(a.is_state_change),
                "source_quote": a.source_quote,
            }
            for a in assertions
        ]

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(assertions)

    def retrieve_prior_states(
        self,
        assertion: AtomicAssertion,
        current_chapter: int,
        current_scene: int = 1,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieves top-k causally prior assertions for the target entity.

        Applies metadata filtering so only facts from earlier chapters—or earlier
        scenes within the same chapter—are returned, then sorts chronologically.
        """

        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        norm_entity = self._normalize_entity(assertion.entity_name)

        # Causal + Domain filter: same entity, earlier timeline, and matching category (or allegiance/life status)
        where_filter = {
            "$and": [
                {"entity_name": {"$eq": norm_entity}},
                {
                    "$or": [
                        {"category": {"$eq": assertion.category.value}},
                        {"category": {"$eq": "allegiance"}},
                    ]
                },
                {
                    "$or": [
                        {"chapter_index": {"$lt": int(current_chapter)}},
                        {
                            "$and": [
                                {"chapter_index": {"$eq": int(current_chapter)}},
                                {"scene_index": {"$lt": int(current_scene)}},
                            ]
                        },
                    ]
                },
            ]
        }

        n_results = min(top_k, total_docs)
        results = self.collection.query(
            query_texts=[assertion.assertion],
            n_results=n_results,
            where=where_filter,
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        candidates: list[dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            candidates.append(
                {
                    "assertion": doc,
                    "metadata": meta,
                    "similarity": round(1.0 - float(dist), 4),
                }
            )

        # Sort chronologically (oldest -> most recent) so latest state is candidates[-1]
        candidates.sort(
            key=lambda item: (
                item["metadata"]["chapter_index"],
                item["metadata"]["scene_index"],
            )
        )
        return candidates
