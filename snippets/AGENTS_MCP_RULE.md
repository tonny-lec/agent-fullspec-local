
## Knowledge & Impact Graph (agent_fullspec MCP)
- 調査・設計・影響範囲確認の最初に、`agent_fullspec` MCP の `rag_search` と `ontology_search_entities` を優先して呼ぶ。
- テーブルやモジュールを変更する前に、`ontology_get_dependencies`（`direction="both"`）で上下流の影響範囲を確認する。
- セッションを跨いで残すべき設計判断・ハマりどころは `memory_append` に保存し、再開時は `memory_get_recent` で参照する（開発リポにはAIファイルを一切置かない）。
