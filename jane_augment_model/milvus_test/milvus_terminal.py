SERVER_URI = None  # 在 main 中设置，供统计使用
#!/usr/bin/env python3

import sys
import json
from typing import List


def _connect_client(uri: str):
    from pymilvus import MilvusClient

    client = MilvusClient(uri=uri)
    return client


def _print_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _list_collections(client) -> List[str]:
    cols = client.list_collections() or []
    print(f"当前集合数量：{len(cols)}")
    if cols:
        for i, c in enumerate(cols):
            print(f"  [{i}] {c}")
    return cols


def _describe_collection(client, name: str) -> None:
    info = client.describe_collection(name)

    def _to_serializable(obj):
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, dict):
            return {str(k): _to_serializable(v) for k, v in obj.items()}
        # 尝试将可迭代容器转换为列表（兼容 protobuf Repeated* 容器）
        try:
            if hasattr(obj, "__iter__") and not isinstance(obj, (bytes, bytearray)):
                return [_to_serializable(x) for x in list(obj)]
        except Exception:
            pass
        # 回退：字符串化
        return str(obj)

    _print_header(f"集合 '{name}' 详情（原始JSON）")
    try:
        print(json.dumps(_to_serializable(info), ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"原始JSON序列化失败：{e}\n转为字符串显示：\n{info}")

    # 友好展示（尽力解析常见字段结构）
    schema = (info.get("schema") if isinstance(info, dict) else None) or {}
    fields = (schema.get("fields") if isinstance(schema, dict) else None) or (info.get("fields") if isinstance(info, dict) else None) or []
    functions = (schema.get("functions") if isinstance(schema, dict) else None) or (info.get("functions") if isinstance(info, dict) else None) or []
    indexes = (info.get("indexes") if isinstance(info, dict) else None) or []
    _print_header(f"集合 '{name}' 字段Schema（友好视图）")
    if fields:
        for f in fields:
            fname = f.get("name") or f.get("field_name")
            ftype = f.get("data_type") or f.get("datatype")
            primary = f.get("is_primary")
            dim = f.get("dim")
            max_len = f.get("max_length")
            enable_analyzer = f.get("enable_analyzer")
            nullable = f.get("nullable")
            default_value = f.get("default_value")
            desc = f.get("description")
            print(f"- 字段: {fname}\n  类型: {ftype}\n  主键: {primary}\n  维度: {dim}\n  最大长度: {max_len}\n  分词: {enable_analyzer}\n  可空: {nullable}\n  默认: {default_value}\n  说明: {desc}")
    else:
        print("（未能解析字段列表，已显示原始JSON）")

    if functions:
        _print_header(f"集合 '{name}' 内置函数（如BM25）")
        for fn in functions:
            try:
                print(json.dumps(_to_serializable(fn), ensure_ascii=False, indent=2))
            except Exception:
                print(str(fn))

    if indexes:
        _print_header(f"集合 '{name}' 索引信息")
        try:
            print(json.dumps(_to_serializable(indexes), ensure_ascii=False, indent=2))
        except Exception:
            print(str(indexes))


def _to_serializable(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    try:
        if hasattr(obj, "__iter__") and not isinstance(obj, (bytes, bytearray)):
            return [_to_serializable(x) for x in list(obj)]
    except Exception:
        pass
    return str(obj)


def _preview_collection_data(client, name: str, uri: str) -> None:
    _print_header(f"预览集合 '{name}' 数据")
    try:
        limit_s = input("显示前N条（默认5）: ").strip() or "5"
        limit = max(1, int(limit_s))
    except Exception:
        limit = 5
    fields_s = input("输出字段（逗号分隔，默认: id,text,tags,metadata）: ").strip()
    output_fields = [f.strip() for f in (fields_s or "id,text,tags,metadata").split(",") if f.strip()]
    expr = input("可选过滤表达式（留空表示不过滤）: ").strip()

    # 优先使用 MilvusClient.query
    try:
        rows = client.query(
            collection_name=name,
            filter=expr if expr else None,
            output_fields=output_fields,
            limit=limit,
        )
        print(json.dumps(_to_serializable(rows), ensure_ascii=False, indent=2))
        return
    except Exception as e:
        print(f"MilvusClient.query 调用失败，尝试回退 ORM：{e}")

    # 回退到 ORM 查询
    try:
        from pymilvus import connections, Collection
        # 解析 host/port
        host_port = uri.replace("http://", "").replace("https://", "")
        host, port = host_port.split(":", 1)
        connections.connect(alias="term", host=host, port=port)
        coll = Collection(name)
        coll.load()
        kwargs = {"output_fields": output_fields}
        if expr:
            kwargs["expr"] = expr
        rows = coll.query(**kwargs)
        # 可能不支持 limit，手动裁剪
        rows = rows[:limit]
        print(json.dumps(_to_serializable(rows), ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"ORM 查询失败：{e}")


def _inspect_indexes_and_samples(client, name: str, uri: str) -> None:
    _print_header(f"检查集合 '{name}' 索引与样本")
    try:
        info = client.describe_collection(name)
    except Exception as e:
        print(f"获取集合信息失败：{e}")
        return

    # 解析字段维度/类型
    schema = (info.get("schema") if isinstance(info, dict) else None) or {}
    fields = (schema.get("fields") if isinstance(schema, dict) else None) or (info.get("fields") if isinstance(info, dict) else None) or []
    dims = {"embedding": None, "tags_embedding": None, "sparse": None}
    for f in fields:
        fname = f.get("name") or f.get("field_name")
        ftype = f.get("data_type") or f.get("datatype")
        if fname in ("embedding", "tags_embedding"):
            dims[fname] = f.get("dim")
        if fname == "sparse":
            dims["sparse"] = ftype
    print("字段维度/类型：")
    print(f" - embedding: dim={dims['embedding']}")
    print(f" - tags_embedding: dim={dims['tags_embedding']}")
    print(f" - sparse: type={dims['sparse']} (稀疏向量内容不可直接输出)")

    # 取样若干行，查看向量维度与文本长度
    try:
        rows = client.query(
            collection_name=name,
            output_fields=["id", "text", "embedding", "tags_embedding"],
            limit=5,
        ) or []
        print("样本预览（最多5条）：")
        for i, r in enumerate(rows):
            rid = r.get("id")
            txt = r.get("text", "") or ""
            emb = r.get("embedding")
            tg = r.get("tags_embedding")
            emb_dim = len(emb) if isinstance(emb, (list, tuple)) else None
            tg_dim = len(tg) if isinstance(tg, (list, tuple)) else None
            print(f"[{i}] id={rid} text_len={len(txt)} embedding_dim={emb_dim} tags_embedding_dim={tg_dim}")
    except Exception as e:
        print(f"查询样本失败：{e}")


def _text_len_stats_from_rows(rows) -> dict:
    total = 0
    s = 0
    mn = None
    mx = 0
    for r in rows or []:
        try:
            txt = (r.get("text") if isinstance(r, dict) else None) or ""
            L = len(txt)
            total += 1
            s += L
            mx = max(mx, L)
            mn = L if mn is None else min(mn, L)
        except Exception:
            continue
    avg = (s / total) if total > 0 else 0.0
    return {"count": total, "avg": avg, "min": (mn or 0), "max": mx}


def _compute_text_length_stats(client, name: str, uri: str) -> None:
    _print_header(f"统计集合 '{name}' 的 text 字段长度（均值/最大/最小）")
    # 优先使用 HTTP 客户端的分页查询（offset + limit）
    batch = 1000
    offset = 0
    total = 0
    s = 0
    mn = None
    mx = 0
    try:
        while True:
            rows = client.query(
                collection_name=name,
                output_fields=["text"],
                limit=batch,
                offset=offset,
            ) or []
            if not rows:
                break
            stats = _text_len_stats_from_rows(rows)
            total += stats["count"]
            s += int(stats["avg"] * stats["count"])  # 避免重复遍历
            mx = max(mx, stats["max"])
            mn = stats["min"] if mn is None else min(mn, stats["min"])
            offset += len(rows)
        if total == 0:
            print("未能读取到任何文本行（可能集合为空）")
            return
        avg = s / total
        print(json.dumps({"count": total, "avg": avg, "min": mn or 0, "max": mx}, ensure_ascii=False, indent=2))
        return
    except Exception as e:
        print(f"分页查询失败，尝试回退到有限采样：{e}")

    # 回退：有限采样（最多 5000 行）
    try:
        limit = 5000
        rows = client.query(
            collection_name=name,
            output_fields=["text"],
            limit=limit,
        ) or []
        stats = _text_len_stats_from_rows(rows)
        stats["sampled"] = len(rows)
        if len(rows) >= limit:
            stats["note"] = "已采样上限（5000），为近似统计"
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"统计失败：{e}")


def _truncate_collection(client, name: str, uri: str) -> None:
    _print_header(f"清空集合 '{name}'（不删除集合）")
    # 优先尝试新客户端 delete 语法
    try:
        res = client.delete(collection_name=name, filter="true")  # 删除全部
        print(f"Delete 调用完成：{res}")
        return
    except Exception as e:
        print(f"MilvusClient.delete 失败：{e}，尝试 ORM 回退")

    # 回退到 ORM：expr=true
    try:
        from pymilvus import connections, Collection
        host_port = uri.replace("http://", "").replace("https://", "")
        host, port = host_port.split(":", 1)
        connections.connect(alias="term_trunc", host=host, port=port)
        coll = Collection(name)
        coll.load()
        r = coll.delete(expr="true")
        print(f"ORM 删除完成：{r}")
    except Exception as e:
        print(f"ORM 清空失败：{e}")


def _drop_collection(client, name: str) -> None:
    if not client.has_collection(name):
        print(f"集合 '{name}' 不存在")
        return
    client.drop_collection(name)
    print(f"已删除集合 '{name}'")


def _server_overview(client) -> None:
    _print_header("Milvus 概览")
    cols = _list_collections(client)
    if cols:
        for c in cols:
            num = "?"
            try:
                # 直接加载集合并统计行数（更稳健）
                from pymilvus import connections, Collection
                alias = "term_cnt"
                if SERVER_URI:
                    host_port = SERVER_URI.replace("http://", "").replace("https://", "")
                    host, port = host_port.split(":", 1)
                else:
                    host, port = "127.0.0.1", "19530"
                try:
                    # 若未连接则建立连接
                    if not connections.has_connection(alias):
                        connections.connect(alias=alias, host=host, port=port)
                except Exception:
                    # 尝试再次连接
                    connections.connect(alias=alias, host=host, port=port)
                coll = Collection(c, using=alias)
                num = coll.num_entities
            except Exception as e:
                print(f" - {c}: 统计失败: {e}")
            print(f" - {c}: 文档数={num}")


def _create_default_schema(name: str, dim: int, uri: str) -> None:
    try:
        # Reuse the default schema from our project helper
        from jane_augment_model.milvusclient import AsyncMilvusClient  # package import
    except Exception:
        try:
            from ..milvusclient import AsyncMilvusClient  # relative import
        except Exception:
            from milvusclient import AsyncMilvusClient  # same directory fallback

    client = AsyncMilvusClient(dim=int(dim), default_collection=name)
    # The constructor ensures collection exists; nothing more to do
    print(f"Ensured default schema collection '{name}' (dim={dim}) exists via helper.")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Milvus 终端 - 查看与管理集合（中文界面）")
    parser.add_argument("--host", default="127.0.0.1", help="Milvus 主机")
    parser.add_argument("--port", default="19530", help="Milvus 端口")
    args = parser.parse_args()

    uri = f"http://{args.host}:{args.port}"
    global SERVER_URI
    SERVER_URI = uri
    try:
        client = _connect_client(uri)
    except Exception as e:
        print(f"连接 Milvus 失败 {uri}: {e}")
        sys.exit(1)

    _server_overview(client)

    menu = (
        "\n请选择操作:\n"
        "  1) 列出所有集合\n"
        "  2) 查看集合详情（含完整Schema）\n"
        "  6) 查看集合数据（预览前N条）\n"
        "  7) 检查三个索引形状与样本\n"
        "  8) 清空集合（不删除集合，仅删除所有数据）\n"
        "  9) 统计 text 字段长度（均值/最大/最小）\n"
        "  3) 删除集合\n"
        "  4) 服务概览\n"
        "  5) 使用默认Schema创建集合（辅助）\n"
        "  0) 退出\n"
        "> "
    )

    while True:
        try:
            choice = input(menu).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break

        if choice == "0":
            print("再见")
            break
        elif choice == "1":
            _print_header("集合列表")
            _list_collections(client)
        elif choice == "2":
            name = input("集合名称: ").strip()
            if name:
                _print_header(f"集合 '{name}' 详情")
                try:
                    _describe_collection(client, name)
                except Exception as e:
                    print(f"查看失败: {e}")
        elif choice == "6":
            name = input("集合名称: ").strip()
            if name:
                try:
                    _preview_collection_data(client, name, uri)
                except Exception as e:
                    print(f"预览失败: {e}")
        elif choice == "7":
            name = input("集合名称: ").strip()
            if name:
                try:
                    _inspect_indexes_and_samples(client, name, uri)
                except Exception as e:
                    print(f"检查失败: {e}")
        elif choice == "8":
            name = input("集合名称: ").strip()
            if name:
                try:
                    _truncate_collection(client, name, uri)
                except Exception as e:
                    print(f"清空失败: {e}")
        elif choice == "9":
            name = input("集合名称: ").strip()
            if name:
                try:
                    _compute_text_length_stats(client, name, uri)
                except Exception as e:
                    print(f"统计失败: {e}")
        elif choice == "3":
            name = input("要删除的集合名称: ").strip()
            if name:
                _print_header(f"删除集合 '{name}'")
                try:
                    _drop_collection(client, name)
                except Exception as e:
                    print(f"删除失败: {e}")
        elif choice == "4":
            _server_overview(client)
        elif choice == "5":
            name = input("新集合名称（默认 default）: ").strip() or "default"
            dim_s = input("向量维度（如 1024）: ").strip() or "1024"
            try:
                _create_default_schema(name=name, dim=int(dim_s), uri=uri)
            except Exception as e:
                print(f"创建失败: {e}")
        else:
            print("无效选择。")


if __name__ == "__main__":
    main()


