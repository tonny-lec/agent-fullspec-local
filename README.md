# agent-fullspec-local

16GB RAM（Windows WSL2 / macOS）でも動作する、**オントロジーだけで担えない領域（状態遷移・実行時認可・RAG/記憶・観測）を含めたフルスペック AI エージェント開発スケルトン**です。

APIキーなし（`LLM_PROVIDER=mock` / `EMBEDDING_PROVIDER=local`）で全層が即座に動作し、環境変数の切替だけで OpenAI / Gemini / Anthropic や Replay テストへ移行できます。

## 構成レイヤーと Web UI

| レイヤー | コンポーネント | ポート (`127.0.0.1`) | 役割 |
|---|---|---|---|
| オントロジー・制約検証 | **Oxigraph** + **pySHACL** | `17878` | RDF/OWL 知識グラフ、依存関係推論（`dependsOn+`）、SHACL スキーマ検証 |
| 手順・状態遷移（耐久実行） | **Temporal** | `17233` (gRPC) / `18233` (UI) | リトライ、タイムアウト、Human-in-the-Loop シグナル待機 |
| 実行時認可・ガードレール | **OPA (Rego)** | `18181` | テナント越境（IDOR）防止、ロール制限、高リスク承認ゲート（Fail-Closed） |
| RAG・ベクトル検索 | **Qdrant** | `16333` (`/dashboard`) | テナント・ロール必須フィルタ付き検索 |
| 冪等台帳・記憶 | **PostgreSQL 16** | `15432` | `idempotency_key` 一意制約による重複実行防止・会話記憶 |
| 可観測性・トレース | **Arize Phoenix** | `16006` (UI/OTLP) | OpenTelemetry トレース収集・確認 |

---

## クイックスタート（WSL2 / macOS）

```bash
git clone https://github.com/tonny-lec/agent-fullspec-local.git
cd agent-fullspec-local
cp .env.example .env
docker compose up -d
uv sync
uv run agent health
uv run agent seed
uv run agent demo
uv run pytest -v
```

### ブラウザで確認できる画面
- Temporal Web UI: http://127.0.0.1:18233
- Arize Phoenix UI: http://127.0.0.1:16006
- Oxigraph SPARQL UI: http://127.0.0.1:17878
- Qdrant Dashboard: http://127.0.0.1:16333/dashboard

---

## 実務向けカスタマイズ箇所

1. **オントロジー・制約**：`ontology/schema.ttl`、`ontology/shapes.shacl.ttl`、`ontology/seed_data.ttl`
2. **認可ポリシー**：`policies/agent_authz.rego`（OPA が `--watch` で自動リロード）
3. **LLM プロバイダ切替**：`.env` の `LLM_PROVIDER` を `openai` / `gemini` / `anthropic` / `replay` / `record` に変更し、対応する API キーを設定（`SSL_CERT_FILE` がある社内環境にも対応）

## 実務データの取り込み（入れ子リポジトリ・非公開運用）

実務プロジェクトのリポジトリを一切汚さず、外側のハーネスフォルダ側（`.gitignore` 対象）にだけ知識とポリシーを取り込めます。

```bash
uv run agent init-local   # local_workspace/ を生成（.gitignore 済み）
uv run agent guard        # local_workspace / .env / policies/local/*.rego の除外確認
# local_workspace/sources.yaml に実務フォルダ・CSV/Excel・DB・ローカルAPIを記述
uv run agent ingest       # 読み取り専用で Oxigraph + Qdrant に取込
uv run agent ask "検索語" --tenant tenant-a --role operator
```

- **実務向けオントロジー追加**：`local_workspace/ontology/*.ttl`（自動マージ）
- **実務向け認可ルール追加**：`policies/local/*.rego`（OPA が `--watch` で自動リロード、`.gitignore` 済み）
- **安全境界**：取り込み対象の `.env` / 秘密鍵 / シークレット列は自動除外・マスクされ、外部ディレクトリへのシンボリックリンク脱出も拒否されます。

## コーディングエージェント連携（MCP サーバー）

入れ子リポジトリ内に AI 設定ファイルを置かずに、外部の AI コーディングエージェント（VS Code / Claude Code / Codex / Cursor / Antigravity 等）からこの基盤をそのまま呼び出せます。

```bash
uv run agent mcp-config   # お使いのクライアント向け設定を表示
```

提供される主な MCP ツール（全7種）：
- `rag_search`：テナント・ロール ACL 付きの Qdrant 検索
- `ontology_search_entities` / `ontology_get_dependencies`：Oxigraph 上のエンティティ検索と上下流影響範囲（Blast Radius）探索
- `policy_check_action`：SHACL ＋ OPA（Fail-Closed）による事前認可チェック
- `memory_get_recent` / `memory_append`：PostgreSQL の作業記憶（シークレット自動マスク）
- `workflow_execute_action`：Temporal ワークフロー実行（高リスク時は人間承認待ちとして即返却）

## 停止・クリーンアップ

```bash
docker compose down
```
