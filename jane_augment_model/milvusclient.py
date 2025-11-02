from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from pymilvus import MilvusClient, DataType, Function, FunctionType, AnnSearchRequest, RRFRanker, WeightedRanker
import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
import threading

try:
    from jane_augment_model.logger import get_logger
except Exception:
    try:
        from .logger import get_logger
    except Exception:  # pragma: no cover
        from logger import get_logger


LOGGER = get_logger("milvusclient")


# 集合加载锁，用于防止并发加载同一集合
collection_locks: Dict[str, threading.Lock] = {}


class AsyncMilvusClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 19530,
        dim: int = 1024,
        index_type: str = "AUTOINDEX",
        metric_type: str = "L2",
        nlist: int = 1024,
        nprobe: int = 10,
        verbose: bool = True,
        default_collection: str = "default",
        max_workers: int = 10,
    ) -> None:
        self.dim = int(dim)
        self.index_type = index_type
        self.metric_type = metric_type
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.executor = ThreadPoolExecutor(max_workers=max(2, int(max_workers)))
        self.verbose = verbose
        self.default_collection = default_collection

        # 新版 MilvusClient API（HTTP）
        self.client = MilvusClient(uri=f"http://{host}:{port}")
        LOGGER.info("MilvusClient connected uri=http://%s:%s", host, port)

        # 如果集合不存在则创建
        if self.client.has_collection(self.default_collection):
            self._log(f"集合 '{self.default_collection}' 已存在")
        else:
            self._create_collection(self.default_collection)

    # -------------- utils --------------
    def _log(self, message: str, data: Any = None) -> None:
        if not self.verbose:
            return
        if data is not None:
            if isinstance(data, np.ndarray):
                LOGGER.info("%s - shape=%s first5=%s", message, data.shape, data[:5])
            elif isinstance(data, (dict, list, tuple)):
                LOGGER.info("%s - %s", message, str(data))
            else:
                LOGGER.info("%s - %s", message, data)
        else:
            LOGGER.info("%s", message)

    # -------------- schema & index --------------
    def _create_collection(self, collection_name: str) -> None:
        if self.client.has_collection(collection_name):
            self._log(f"集合 '{collection_name}' 已存在，直接使用")
            return

        self._log(f"集合 '{collection_name}' 不存在，开始创建新schema")

        schema = MilvusClient.create_schema(auto_id=False)

        # 主键
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=64,
            description="document id",
        )

        # 内容向量
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dim,
            description="content dense embedding",
        )

        # 文本字段（对齐官网命名：text），启用 analyzer 以便 BM25 生成稀疏向量
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            description="text content",
        )

        # 自定义 tags（字符串数组）
        schema.add_field(
            field_name="tags",
            datatype=DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=16,
            max_length=128,
            description="tags array",
        )

        # 标签向量
        schema.add_field(
            field_name="tags_embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dim,
            description="tags dense embedding",
        )

        # 稀疏向量（由 BM25 函数自动生成）- 与官网命名对齐：sparse
        schema.add_field(
            field_name="sparse",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
            description="text sparse embedding (BM25)",
        )

        # 元数据 JSON（可选）
        schema.add_field(
            field_name="metadata",
            datatype=DataType.JSON,
            description="document metadata",
        )

        # 添加 BM25 函数：text -> sparse（对齐官网示例）
        bm25_function = Function(
            name="content_bm25_emb",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )
        schema.add_function(bm25_function)
        self._log("添加BM25函数", "text -> sparse")

        # 三类索引：embedding、tags_embedding、sparse
        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="embedding",
            index_name="content_embedding_index",
            index_type=self.index_type,
            metric_type=self.metric_type,
        )

        index_params.add_index(
            field_name="tags_embedding",
            index_name="tags_embedding_index",
            index_type=self.index_type,
            metric_type=self.metric_type,
        )

        index_params.add_index(
            field_name="sparse",
            index_name="sparse_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
            },
        )

        # 创建集合
        self.client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )
        self._log("集合创建完成", "包含字段: id, embedding, text, tags, tags_embedding, sparse, metadata")

    # -------------- insert --------------
    async def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        embeddings: Optional[np.ndarray] = None,
        ids: Optional[List[str]] = None,
        tags: Optional[List[List[str]]] = None,
        tags_embeddings: Optional[np.ndarray] = None,
        collection_name: Optional[str] = None,
    ) -> bool:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            if embeddings is None:
                self._log("添加文档失败", "必须提供embeddings参数")
                return False

            return await self.insert(
                texts=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
                tags=tags,
                tags_embeddings=tags_embeddings,
                collection_name=collection_name,
            )
        except Exception as e:
            self._log("添加文档失败", str(e))
            return False

    async def insert(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        tags: Optional[List[List[str]]] = None,
        tags_embeddings: Optional[np.ndarray] = None,
        collection_name: Optional[str] = None,
    ) -> bool:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            self._log("开始插入数据", f"文本数量: {len(texts)} 嵌入形状: {getattr(embeddings, 'shape', None)}")

            if metadatas is None:
                metadatas = [{"source": "document"} for _ in texts]

            if ids is None:
                import uuid
                ids = [str(uuid.uuid4()) for _ in texts]

            # 形状与长度校验
            if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            if isinstance(tags_embeddings, np.ndarray) and tags_embeddings.ndim == 1:
                tags_embeddings = tags_embeddings.reshape(1, -1)

            n_docs = len(texts)
            if isinstance(embeddings, np.ndarray) and embeddings.shape[0] != n_docs:
                self._log("警告", f"embeddings数量{embeddings.shape[0]} != 文本数量{n_docs}")
                if embeddings.shape[0] > n_docs:
                    embeddings = embeddings[:n_docs]
                else:
                    return False

            if tags is None or len(tags) != n_docs:
                tags = (tags or [])[:n_docs] + [[] for _ in range(max(0, n_docs - len(tags or [])))]

            if tags_embeddings is None:
                tags_embeddings_list = [[0.0] * self.dim for _ in range(n_docs)]
            else:
                if isinstance(tags_embeddings, np.ndarray) and tags_embeddings.shape[0] != n_docs:
                    self._log("警告", f"tags_embeddings数量{tags_embeddings.shape[0]} != 文本数量{n_docs}")
                    if tags_embeddings.shape[0] > n_docs:
                        tags_embeddings = tags_embeddings[:n_docs]
                    else:
                        # 补齐
                        pad = np.zeros((n_docs - tags_embeddings.shape[0], tags_embeddings.shape[1]))
                        tags_embeddings = np.vstack([tags_embeddings, pad])
                tags_embeddings_list = tags_embeddings.tolist() if isinstance(tags_embeddings, np.ndarray) else tags_embeddings

            # 维度对齐
            emb_list = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
            if len(emb_list[0]) != self.dim:
                if len(emb_list[0]) > self.dim:
                    emb_list = [v[: self.dim] for v in emb_list]
                else:
                    self._log("错误", f"向量维度{len(emb_list[0])} < 集合维度{self.dim}")
                    return False

            for i, tvec in enumerate(tags_embeddings_list):
                if len(tvec) != self.dim:
                    if len(tvec) > self.dim:
                        tags_embeddings_list[i] = tvec[: self.dim]
                    else:
                        tags_embeddings_list[i] = tvec + [0.0] * (self.dim - len(tvec))

            # 规范化 tags
            processed_tags: List[List[str]] = []
            for ts in tags:
                if isinstance(ts, list):
                    processed_tags.append([str(x)[:128] for x in ts][:16])
                elif isinstance(ts, str):
                    processed_tags.append([ts[:128]])
                else:
                    processed_tags.append([])

            # 组织字典数据（对齐官网字段：text）
            data_list: List[Dict[str, Any]] = []
            for i in range(n_docs):
                data_list.append(
                    {
                        "id": ids[i],
                        "embedding": emb_list[i],
                        "text": texts[i],
                        "tags": processed_tags[i],
                        "tags_embedding": tags_embeddings_list[i],
                        # sparse 由 BM25 生成
                        "metadata": metadatas[i],
                    }
                )

            loop = asyncio.get_event_loop()
            def _insert() -> Any:
                return self.client.insert(collection_name=collection_name, data=data_list)

            res = await loop.run_in_executor(self.executor, _insert)
            self._log("插入完成", res)
            return True
        except Exception as e:
            self._log("插入数据失败", str(e))
            return False

    # -------------- search --------------
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        max_tokens: int = 50000,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._search_sync,
                query_embedding,
                top_k,
                max_tokens,
                collection_name,
            )
        except Exception as e:
            self._log("搜索失败", str(e))
            return []

    def _search_sync(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        max_tokens: int,
        collection_name: str,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)

            results = self.client.search(
                collection_name=collection_name,
                data=[query_embedding[0].tolist()],
                anns_field="embedding",
                search_params={"metric_type": self.metric_type, "params": {"nprobe": self.nprobe}},
                limit=top_k * 2,
                output_fields=["id", "text", "tags", "metadata"],
            )

            cleaned: List[Tuple[str, float, Dict[str, Any]]] = []
            total_tokens = 0.0

            for hit in (results[0] if results else []):
                try:
                    entity = hit.get("entity", {})
                    content = entity.get("text", "")
                    if not content:
                        continue
                    text = self._clean_text(content)
                    est_tokens = len(text.split()) * 1.5
                    if total_tokens + est_tokens > max_tokens:
                        break
                    meta = entity.get("metadata", {}) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    meta["id"] = entity.get("id", "")
                    meta["tags"] = entity.get("tags", [])
                    meta["search_type"] = "content_similarity"
                    cleaned.append((text, hit.get("distance", 0.0), meta))
                    total_tokens += est_tokens
                    if len(cleaned) >= top_k:
                        break
                except Exception:
                    continue
            return cleaned
        except Exception as e:
            self._log("搜索失败", str(e))
            return []

    def _clean_text(self, text: str) -> str:
        cleaned = re.sub(r'[^\w\s\u4e00-\u9fff.,?!;:()\[\]{}"\'-]+', ' ', text)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    async def search_by_tags_similarity(
        self,
        query_embedding: np.ndarray,
        top_k: int = 50,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._search_by_tags_sync,
                query_embedding,
                top_k,
                collection_name,
            )
        except Exception as e:
            self._log("按tags搜索失败", str(e))
            return []

    def _search_by_tags_sync(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        collection_name: str,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)

            results = self.client.search(
                collection_name=collection_name,
                data=[query_embedding[0].tolist()],
                anns_field="tags_embedding",
                search_params={"metric_type": self.metric_type, "params": {"nprobe": self.nprobe}},
                limit=min(top_k, 500),
                output_fields=["id", "text", "tags", "metadata"],
            )

            final: List[Tuple[str, float, Dict[str, Any]]] = []
            for hit in (results[0] if results else []):
                try:
                    entity = hit.get("entity", {})
                    content = entity.get("text", "")
                    if not content:
                        continue
                    text = self._clean_text(content)
                    meta = entity.get("metadata", {}) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    meta["id"] = entity.get("id", "")
                    meta["tags"] = entity.get("tags", [])
                    meta["search_type"] = "tags_similarity"
                    final.append((text, hit.get("distance", 0.0), meta))
                except Exception:
                    continue
            return final
        except Exception as e:
            self._log("Tags embedding搜索失败", str(e))
            return []

    async def search_sparse_fulltext(
        self,
        query_text: str,
        top_k: int = 10,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._search_sparse_sync,
                query_text,
                top_k,
                collection_name,
            )
        except Exception as e:
            self._log("Sparse搜索失败", str(e))
            return []

    def _search_sparse_sync(
        self,
        query_text: str,
        top_k: int,
        collection_name: str,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            results = self.client.search(
                collection_name=collection_name,
                data=[query_text],
                anns_field="sparse",
                search_params={"metric_type": "BM25", "params": {"drop_ratio_search": 0.2}},
                limit=top_k,
                output_fields=["id", "text", "tags", "metadata"],
            )

            final: List[Tuple[str, float, Dict[str, Any]]] = []
            for hit in (results[0] if results else []):
                try:
                    entity = hit.get("entity", {})
                    content = entity.get("text", "")
                    if not content:
                        continue
                    text = self._clean_text(content)
                    meta = entity.get("metadata", {}) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    meta["id"] = entity.get("id", "")
                    meta["tags"] = entity.get("tags", [])
                    meta["search_type"] = "sparse"
                    final.append((text, hit.get("distance", 0.0), meta))
                except Exception:
                    continue
            return final
        except Exception as e:
            self._log("Sparse搜索失败", str(e))
            return []

    async def hybrid_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        tags_query_embedding: Optional[np.ndarray] = None,
        top_k: int = 5,
        tags_weight: float = 0.3,
        sparse_weight: float = 0.3,
        content_weight: float = 0.4,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._hybrid_search_sync,
                query_text,
                query_embedding,
                tags_query_embedding,
                top_k,
                tags_weight,
                sparse_weight,
                content_weight,
                collection_name,
            )
        except Exception as e:
            self._log("混合搜索失败", str(e))
            return []

    def _hybrid_search_sync(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        tags_query_embedding: Optional[np.ndarray],
        top_k: int,
        tags_weight: float,
        sparse_weight: float,
        content_weight: float,
        collection_name: str,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)
            if tags_query_embedding is None:
                tags_query_embedding = query_embedding
            elif tags_query_embedding.ndim == 1:
                tags_query_embedding = tags_query_embedding.reshape(1, -1)

            req_tags = AnnSearchRequest(
                data=[tags_query_embedding[0].tolist()],
                anns_field="tags_embedding",
                param={"metric_type": self.metric_type, "nprobe": self.nprobe},
                limit=top_k,
            )

            req_sparse = AnnSearchRequest(
                data=[query_text],
                anns_field="sparse",
                param={"metric_type": "BM25", "drop_ratio_search": 0.2},
                limit=top_k,
            )

            req_content = AnnSearchRequest(
                data=[query_embedding[0].tolist()],
                anns_field="embedding",
                param={"metric_type": self.metric_type, "nprobe": self.nprobe},
                limit=top_k,
            )

            if abs(tags_weight - sparse_weight) < 0.01 and abs(sparse_weight - content_weight) < 0.01:
                ranker = RRFRanker(100)
            else:
                ranker = WeightedRanker(tags_weight, sparse_weight, content_weight)

            results = self.client.hybrid_search(
                collection_name=collection_name,
                reqs=[req_tags, req_sparse, req_content],
                ranker=ranker,
                limit=top_k,
                output_fields=["id", "text", "tags", "metadata"],
            )

            final: List[Tuple[str, float, Dict[str, Any]]] = []
            for hit in (results[0] if results else []):
                try:
                    entity = hit.get("entity", {})
                    content = entity.get("text", "")
                    if not content:
                        continue
                    text = self._clean_text(content)
                    meta = entity.get("metadata", {}) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    meta["id"] = entity.get("id", "")
                    meta["tags"] = entity.get("tags", [])
                    meta["search_type"] = "hybrid"
                    final.append((text, hit.get("distance", 0.0), meta))
                except Exception:
                    continue
            return final
        except Exception as e:
            self._log("混合搜索失败", str(e))
            return []

    async def hybrid_search_with_filter(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        tags_query_embedding: Optional[np.ndarray] = None,
        top_k: int = 5,
        tags_weight: float = 0.3,
        sparse_weight: float = 0.3,
        content_weight: float = 0.4,
        collection_name: Optional[str] = None,
        expr_filter: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if collection_name is None:
                collection_name = self.default_collection

            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._hybrid_search_with_filter_sync,
                query_text,
                query_embedding,
                tags_query_embedding,
                top_k,
                tags_weight,
                sparse_weight,
                content_weight,
                collection_name,
                expr_filter,
            )
        except Exception as e:
            self._log("带过滤的混合搜索失败", str(e))
            return []

    def _hybrid_search_with_filter_sync(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        tags_query_embedding: Optional[np.ndarray],
        top_k: int,
        tags_weight: float,
        sparse_weight: float,
        content_weight: float,
        collection_name: str,
        expr_filter: Optional[str],
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)
            if tags_query_embedding is None:
                tags_query_embedding = query_embedding
            elif tags_query_embedding.ndim == 1:
                tags_query_embedding = tags_query_embedding.reshape(1, -1)

            reqs = []
            weights: List[float] = []

            req_tags = AnnSearchRequest(
                data=[tags_query_embedding[0].tolist()],
                anns_field="tags_embedding",
                param={"metric_type": self.metric_type, "nprobe": self.nprobe},
                limit=top_k * 5,
                expr=expr_filter,
            )
            reqs.append(req_tags)
            weights.append(tags_weight)

            if sparse_weight > 0 and query_text:
                req_sparse = AnnSearchRequest(
                    data=[query_text],
                    anns_field="sparse",
                    param={"metric_type": "BM25", "drop_ratio_search": 0.2},
                    limit=top_k * 5,
                    expr=expr_filter,
                )
                reqs.append(req_sparse)
                weights.append(sparse_weight)

            req_content = AnnSearchRequest(
                data=[query_embedding[0].tolist()],
                anns_field="embedding",
                param={"metric_type": self.metric_type, "nprobe": self.nprobe},
                limit=top_k * 5,
                expr=expr_filter,
            )
            reqs.append(req_content)
            weights.append(content_weight)

            ranker = WeightedRanker(*weights)
            results = self.client.hybrid_search(
                collection_name=collection_name,
                reqs=reqs,
                ranker=ranker,
                limit=top_k,
                output_fields=["id", "text", "tags", "metadata"],
            )

            final: List[Tuple[str, float, Dict[str, Any]]] = []
            for hit in (results[0] if results else []):
                try:
                    entity = hit.get("entity", {})
                    content = entity.get("text", "")
                    if not content:
                        continue
                    text = self._clean_text(content)
                    meta = entity.get("metadata", {}) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    meta["id"] = entity.get("id", "")
                    meta["tags"] = entity.get("tags", [])
                    meta["search_type"] = "filtered_hybrid"
                    final.append((text, hit.get("distance", 0.0), meta))
                except Exception:
                    continue
            return final
        except Exception as e:
            self._log("带过滤的混合搜索失败", str(e))
            return []

    # -------------- stats & close --------------
    async def get_collection_stats(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        try:
            if collection_name is None:
                collection_name = self.default_collection
            loop = asyncio.get_event_loop()
            def _stats() -> Dict[str, Any]:
                info = self.client.describe_collection(collection_name)
                return {
                    "total_documents": info.get("num_entities", 0),
                    "collection_name": collection_name,
                }
            return await loop.run_in_executor(self.executor, _stats)
        except Exception as e:
            self._log("获取统计信息失败", str(e))
            return {}

    def close(self) -> None:
        try:
            if hasattr(self, "executor"):
                self.executor.shutdown(wait=False)
            self._log("Milvus 客户端已关闭")
        except Exception as e:
            LOGGER.error("关闭客户端失败: %s", str(e))


__all__ = ["AsyncMilvusClient"]


