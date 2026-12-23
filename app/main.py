"""FastAPI application for hybrid RAG retrieval and optional generation."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from app.agent import GroundedAgent
from app.audit import (
    AuditEvent,
    AuditStore,
    MemoryAuditStore,
    PostgresAuditStore,
    parse_since,
    query_sha256,
)
from app.auth import (
    Principal,
    TenantRegistry,
    get_principal,
    require_admin,
    require_collection_read,
    require_collection_write,
)
from app.config import Settings, get_settings
from app.db import create_pool, ensure_schema
from app.embeddings import build_embedder
from app.extract import ExtractionError
from app.generation import GenerationConfigError, GenerationDisabledError, generate_answer
from app.pii import PIIScrubber, build_scrubber, install_log_scrubbing
from app.safety import (
    SizeLimitError,
    SSRFBlockedError,
    UnsupportedFileTypeError,
    URLFetchError,
    fetch_url_safely,
    validate_collection_name,
)
from app.search import search_bm25, search_hybrid, search_vector
from app.uploads import (
    UploadedItem,
    ingest_single_document,
    parse_multipart_form,
    read_request_body_limited,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_INGEST_PATH_RE = re.compile(r"^/collections/(.+)/documents$")
_DELETE_COL_PATH_RE = re.compile(r"^/collections/(.+)$")
_AUDIT_FIELD_MAX_CHARS = 256

DESCRIPTION = (
    "Hybrid retrieval over 33 public NYC DOHMH restaurant-regulation documents: "
    "pgvector cosine search, Postgres full-text search (`mode=bm25`, ts_rank_cd), "
    "and reciprocal rank fusion (`mode=hybrid`).\n\n"
    "`GET /search` is open (retrieval only). `POST /ask` (LLM answer generation) "
    "returns 501 unless a generation provider is configured; it is off on the public demo.\n\n"
    "Retrieval quality is measured with a 66-question eval set (Recall@k, MRR, nDCG); "
    "code and results: https://github.com/gershee/rag-eval-service. "
    "Free tier: the first request after 15 min idle can take ~30 s."
)


class SearchHit(BaseModel):
    chunk_id: int
    collection: str = "demo"
    doc_id: str
    strategy: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    title: str
    url: str
    format: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    collection: str = "demo"
    mode: Literal["vector", "bm25", "hybrid"]
    strategy: Literal["fixed", "structure"]
    k: int
    latency_ms: float
    results: list[SearchHit]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection: str = Field(default="demo")
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    strategy: Literal["fixed", "structure"] = "structure"


class AskResponse(BaseModel):
    query: str
    collection: str = "demo"
    answer: str
    mode: Literal["vector", "bm25", "hybrid"]
    strategy: Literal["fixed", "structure"]
    sources: list[SearchHit]
    refused: bool | None = None
    citations: list[int] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    database: str
    chunk_counts: dict[str, int]
    ingested_doc_ids: list[str]
    generation_provider: str
    uploads_enabled: bool = False


class CollectionSummary(BaseModel):
    name: str
    doc_count: int
    chunk_counts: dict[str, int]


class CollectionsResponse(BaseModel):
    uploads_enabled: bool
    default_collection: str
    collections: list[CollectionSummary]


class IngestedDocumentSummary(BaseModel):
    doc_id: str
    title: str
    url: str
    format: str
    bytes: int
    raw_text_chars: int
    chunks: dict[str, int]
    pii_redactions: dict[str, int] = Field(default_factory=dict)


class UploadDocumentsResponse(BaseModel):
    collection: str
    ingested: list[IngestedDocumentSummary]
    total_documents: int
    total_chunks: dict[str, int]


class DeleteCollectionResponse(BaseModel):
    collection: str
    deleted_documents: int


def _record_metrics(app: FastAPI, mode: str, strategy: str, latency_ms: float) -> None:
    metrics = app.state.metrics
    metrics["total_search_requests"] += 1
    metrics["total_latency_ms"] += latency_ms
    metrics["by_mode_strategy"][f"{mode}:{strategy}"] += 1


def _validate_collection_or_422(name: str) -> str:
    try:
        return validate_collection_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _resolve_strategies(strategy: str | None) -> list[str]:
    val = (strategy or "all").strip().lower()
    if val == "all":
        return ["fixed", "structure"]
    if val in {"fixed", "structure"}:
        return [val]
    raise HTTPException(status_code=422, detail=f"Invalid strategy {strategy!r}.")


def _classify_audited_route(method: str, path: str) -> tuple[str | None, str | None]:
    """Return (action, fallback_collection) if (method, path) is an audited route."""
    m = method.upper()
    if m == "GET" and path == "/search":
        return "search", None
    if m == "POST" and path == "/ask":
        return "ask", None
    if m == "GET" and path == "/collections":
        return "list_collections", None
    if m == "GET" and path in ("/audit", "/audit/verify"):
        return "audit_read", None
    if m == "POST":
        match = _INGEST_PATH_RE.match(path)
        if match:
            return "ingest", urllib.parse.unquote(match.group(1))
    if m == "DELETE":
        match = _DELETE_COL_PATH_RE.match(path)
        if match:
            return "delete_collection", urllib.parse.unquote(match.group(1))
    return None, None


def _clean_audit_str(value: str, max_len: int = _AUDIT_FIELD_MAX_CHARS) -> str:
    return value.replace("\x00", "")[:max_len]


def _dedupe_doc_ids(hits: list[dict]) -> list[str]:
    seen: set[str] = set()
    doc_ids: list[str] = []
    for hit in hits:
        doc_id = str(hit.get("doc_id") or "")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            doc_ids.append(doc_id)
    return doc_ids


def _get_audit_store(app: FastAPI) -> AuditStore:
    existing = getattr(app.state, "audit_store", None)
    if existing is not None:
        return existing
    pool = getattr(app.state, "pool", None)
    if isinstance(pool, ConnectionPool):
        store: AuditStore = PostgresAuditStore(pool)
        app.state.audit_store = store
        return store
    mem_store = getattr(app.state, "_memory_audit_store", None)
    if mem_store is None:
        mem_store = MemoryAuditStore()
        app.state._memory_audit_store = mem_store
    return mem_store


def _run_retrieval(
    *,
    request: Request,
    query: str,
    collection: str,
    k: int,
    mode: Literal["vector", "bm25", "hybrid"],
    strategy: Literal["fixed", "structure"],
) -> tuple[list[dict], float]:
    col = _validate_collection_or_422(collection)
    settings: Settings = request.app.state.settings
    pool = request.app.state.pool
    embedder = request.app.state.embedder

    if pool is None:
        raise HTTPException(status_code=503, detail="Database pool is not initialized.")

    t0 = time.perf_counter()
    query_vec: list[float] | None = None
    if mode in ("vector", "hybrid"):
        if embedder is None:
            raise HTTPException(status_code=503, detail="Embedding model is not loaded.")
        query_vec = embedder.embed_query(query)

    with pool.connection() as conn:
        if mode == "vector":
            assert query_vec is not None
            hits = search_vector(conn, query_vec, strategy=strategy, k=k, collection=col)
        elif mode == "bm25":
            hits = search_bm25(conn, query, strategy=strategy, k=k, collection=col)
        else:
            assert query_vec is not None
            hits = search_hybrid(
                conn,
                query,
                query_vec,
                strategy=strategy,
                k=k,
                rrf_k=settings.rrf_k,
                candidate_pool=settings.rrf_candidate_pool,
                collection=col,
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    _record_metrics(request.app, mode, strategy, latency_ms)
    return hits, latency_ms


def create_app(
    settings: Settings | None = None,
    *,
    init_resources: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI app."""
    cfg = settings or get_settings()
    tenant_registry = TenantRegistry.from_settings(cfg)
    if cfg.auth_mode == "api_key" and len(tenant_registry) == 0:
        raise ValueError(
            "AUTH_MODE=api_key requires at least one tenant configured via "
            "TENANTS_JSON or TENANTS_FILE."
        )

    pii_scrubber = build_scrubber(cfg)
    if pii_scrubber is not None and cfg.pii_scrub_logs:
        install_log_scrubbing(pii_scrubber)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.tenant_registry = tenant_registry
        app.state.pii_scrubber = pii_scrubber
        if not hasattr(app.state, "grounded_agent") or app.state.grounded_agent is None:
            app.state.grounded_agent = GroundedAgent()
        app.state.started_at = time.time()
        app.state.metrics = {
            "total_search_requests": 0,
            "total_latency_ms": 0.0,
            "by_mode_strategy": defaultdict(int),
        }

        if init_resources:
            logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))
            if pii_scrubber is not None and cfg.pii_scrub_logs:
                install_log_scrubbing(pii_scrubber)
            logger.info(
                "Initializing DB schema, pool, and loading embedder %s",
                cfg.embedding_model,
            )
            ensure_schema(cfg.database_url)
            pool = create_pool(cfg.database_url, min_size=1, max_size=8)
            embedder = build_embedder(cfg.embedding_model, cfg.embedding_backend)
            app.state.pool = pool
            app.state.embedder = embedder
            if getattr(app.state, "audit_store", None) is None:
                app.state.audit_store = (
                    PostgresAuditStore(pool)
                    if isinstance(pool, ConnectionPool)
                    else MemoryAuditStore()
                )
            try:
                yield
            finally:
                pool.close()
        else:
            if not hasattr(app.state, "pool"):
                app.state.pool = None
            if not hasattr(app.state, "embedder"):
                app.state.embedder = None
            if getattr(app.state, "audit_store", None) is None:
                app.state.audit_store = (
                    PostgresAuditStore(app.state.pool)
                    if isinstance(app.state.pool, ConnectionPool)
                    else MemoryAuditStore()
                )
            yield

    app = FastAPI(
        title="NYC Restaurant Regulations RAG & Retrieval-Eval Service",
        description=DESCRIPTION,
        version="0.1.0",
        docs_url=None,
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.settings = cfg
    app.state.tenant_registry = tenant_registry
    app.state.pii_scrubber = pii_scrubber
    app.state.grounded_agent = GroundedAgent()
    app.state.audit_store = None
    app.state.started_at = time.time()
    app.state.metrics = {
        "total_search_requests": 0,
        "total_latency_ms": 0.0,
        "by_mode_strategy": defaultdict(int),
    }

    @app.middleware("http")
    async def audit_and_request_id_middleware(request: Request, call_next) -> Response:
        app_settings: Settings = request.app.state.settings
        action, path_collection = _classify_audited_route(request.method, request.url.path)
        audit_active = app_settings.audit_enabled and app_settings.auth_mode != "off"
        store = _get_audit_store(request.app) if audit_active else None

        inbound_id = (request.headers.get("x-request-id") or "").strip()
        request_id = uuid.uuid4().hex
        if inbound_id and _REQUEST_ID_RE.match(inbound_id):
            already_used = False
            if audit_active and action is not None and store is not None:
                try:
                    already_used = await run_in_threadpool(store.has_request_id, inbound_id)
                except Exception:
                    already_used = False
            if not already_used:
                request_id = inbound_id

        request.state.request_id = request_id
        audit_ctx: dict[str, Any] = {
            "tenant_id": None,
            "key_id": None,
            "collection": None,
            "query_sha256": None,
            "raw_query": None,
            "retrieved_doc_ids": [],
        }
        request.state.audit = audit_ctx

        t0 = time.perf_counter()
        unhandled_exc: Exception | None = None
        response: Response | None = None
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            unhandled_exc = exc
            status_code = 500
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if action is not None:
            tenant_id = audit_ctx.get("tenant_id")
            key_id = audit_ctx.get("key_id")
            if tenant_id is None:
                if app_settings.auth_mode == "off":
                    tenant_id = "anonymous"
                else:
                    principal = request.app.state.tenant_registry.authenticate(request.headers)
                    if principal is not None:
                        tenant_id = principal.tenant_id
                        key_id = principal.key_id
                    else:
                        tenant_id = "unauthenticated"

            collection = audit_ctx.get("collection")
            if collection is None:
                if path_collection is not None:
                    collection = path_collection
                elif "collection" in request.query_params:
                    collection = request.query_params.get("collection")
                elif action == "search":
                    collection = app_settings.default_collection

            raw_query = audit_ctx.get("raw_query")
            q_hash = audit_ctx.get("query_sha256")
            if q_hash is None and action == "search":
                q_param = request.query_params.get("q")
                if q_param:
                    raw_query = q_param
                    q_hash = query_sha256(q_param)

            query_preview: str | None = None
            if app_settings.audit_store_query_preview and isinstance(raw_query, str) and raw_query:
                preview_scrubber = request.app.state.pii_scrubber or PIIScrubber()
                query_preview = preview_scrubber.scrub_text(raw_query)[:200]

            clean_path = _clean_audit_str(request.url.path)
            clean_collection = _clean_audit_str(str(collection)) if collection is not None else None

            if audit_active and store is not None:
                event = AuditEvent(
                    request_id=request_id,
                    tenant_id=str(tenant_id),
                    key_id=str(key_id) if key_id is not None else None,
                    action=action,
                    method=request.method.upper(),
                    path=clean_path,
                    collection=clean_collection,
                    query_sha256=str(q_hash) if q_hash is not None else None,
                    query_preview=query_preview,
                    retrieved_doc_ids=tuple(audit_ctx.get("retrieved_doc_ids") or ()),
                    latency_ms=latency_ms,
                    status=status_code,
                )
                try:
                    await run_in_threadpool(store.append, event)
                except Exception as audit_exc:
                    err_scrubber = request.app.state.pii_scrubber or PIIScrubber()
                    logger.error(
                        "Audit append failed for request_id=%s: %s",
                        request_id,
                        err_scrubber.scrub_text(str(audit_exc)),
                    )
                    if app_settings.audit_fail_closed:
                        return JSONResponse(
                            status_code=503,
                            content={"detail": "Audit log unavailable; request not served."},
                            headers={"X-Request-ID": request_id},
                        )

            logger.info(
                "audit request_id=%s tenant=%s action=%s collection=%s status=%d latency_ms=%.3f",
                request_id,
                tenant_id,
                action,
                clean_collection or "-",
                status_code,
                latency_ms,
            )
            if logger.isEnabledFor(logging.DEBUG) and isinstance(raw_query, str) and raw_query:
                debug_scrubber = request.app.state.pii_scrubber or PIIScrubber()
                logger.debug(
                    "audit query request_id=%s query=%s",
                    request_id,
                    debug_scrubber.scrub_text(raw_query),
                )

        if unhandled_exc is not None:
            raise unhandled_exc

        assert response is not None
        response.headers["X-Request-ID"] = request_id
        return response

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def index(request: Request) -> HTMLResponse:
        app_settings: Settings = request.app.state.settings
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        if not app_settings.uploads_enabled:
            html = html.replace("<!-- COLLECTION_CONTROL -->", "").replace(
                "<!-- UPLOAD_PANEL -->", ""
            )
            return HTMLResponse(html)

        default_col = app_settings.default_collection
        max_mb = max(1, round(app_settings.max_upload_bytes / (1024 * 1024)))
        collection_control = (
            '<label class="field">\n'
            '  <span class="field-label">Collection</span>\n'
            '  <select id="collection" name="collection">\n'
            f'    <option value="{default_col}" selected>{default_col} (NYC regulations)</option>\n'
            "  </select>\n"
            "</label>"
        )
        upload_panel = (
            '<section id="upload-section" class="section" aria-labelledby="upload-heading">\n'
            '  <h2 id="upload-heading">Try your own docs</h2>\n'
            '  <div class="panel">\n'
            '    <form id="upload-form" class="upload-form">\n'
            '      <div class="upload-row">\n'
            '        <label class="field">\n'
            '          <span class="field-label">Collection name</span>\n'
            '          <input id="upload-collection" name="collection" type="text" required '
            'maxlength="63" pattern="[a-z0-9][a-z0-9_-]*" value="my-docs" '
            'placeholder="e.g. my-docs">\n'
            "        </label>\n"
            '        <label class="field">\n'
            '          <span class="field-label">Files (PDF, HTML, MD, TXT, DOCX)</span>\n'
            '          <input id="upload-files" name="files" type="file" multiple '
            'accept=".pdf,.html,.htm,.md,.markdown,.txt,.docx">\n'
            "        </label>\n"
            "      </div>\n"
            '      <div class="upload-url-row">\n'
            '        <label class="field">\n'
            '          <span class="field-label">Or fetch a public web page URL</span>\n'
            '          <input id="upload-url" name="url" type="url" '
            'placeholder="https://example.com/guide.html">\n'
            "        </label>\n"
            '        <button id="upload-btn" type="submit" class="btn-primary">'
            "Upload &amp; index</button>\n"
            "      </div>\n"
            "    </form>\n"
            '    <p class="small-print">'
            f"Supports PDF, HTML/URL, Markdown, plain text, and DOCX. Limits: {max_mb} MB/file, "
            f"{app_settings.max_collection_files} files/collection."
            "</p>\n"
            "  </div>\n"
            '  <p id="upload-status" class="status-line" role="status" aria-live="polite"></p>\n'
            "</section>"
        )
        html = html.replace("<!-- COLLECTION_CONTROL -->", collection_control).replace(
            "<!-- UPLOAD_PANEL -->", upload_panel
        )
        return HTMLResponse(html)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")

    @app.get("/docs", include_in_schema=False)
    def custom_swagger_ui_html() -> HTMLResponse:
        swagger = get_swagger_ui_html(
            openapi_url=app.openapi_url or "/openapi.json",
            title=f"{app.title} - API docs",
            swagger_favicon_url="/static/favicon.svg",
        )
        html = swagger.body.decode("utf-8")
        html = html.replace(
            "<head>",
            '<head>\n    <meta name="viewport" content="width=device-width, initial-scale=1">',
            1,
        )
        topbar = (
            '<nav class="rag-topbar" aria-label="Demo navigation" '
            'style="display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;'
            "background:#0b0c0e;color:#f4f1eb;border-bottom:1px solid rgba(244,241,235,.12);"
            "padding:10px 16px;"
            'font:500 14px/1.4 ui-sans-serif,system-ui,-apple-system,sans-serif;">'
            '<a href="/" style="color:#f2a56f;text-decoration:none;font-weight:600;">'
            "← Demo home</a>"
            '<a href="https://github.com/gershee/rag-eval-service" '
            'style="color:#f4f1eb;text-decoration:none;">GitHub</a>'
            '<a href="https://gershlabs.dev/work/rag-eval-service/" '
            'style="color:#f4f1eb;text-decoration:none;">Case study</a>'
            "</nav>"
        )
        html = html.replace("<body>", f"<body>\n    {topbar}", 1)
        return HTMLResponse(html)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pool = getattr(request.app.state, "pool", None)
        if pool is None:
            raise HTTPException(status_code=503, detail="Database pool not available")

        app_settings: Settings = request.app.state.settings
        default_col = app_settings.default_collection
        try:
            with pool.connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.execute(
                    "SELECT strategy, COUNT(*) FROM chunks "
                    "WHERE collection = %s GROUP BY strategy;",
                    (default_col,),
                )
                counts = {row[0]: int(row[1]) for row in cur.fetchall()}
                cur.execute(
                    "SELECT doc_id FROM documents WHERE collection = %s ORDER BY doc_id;",
                    (default_col,),
                )
                doc_ids = [row[0] for row in cur.fetchall()]
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Database check failed: {exc}") from exc

        return HealthResponse(
            status="ok",
            database="ok",
            chunk_counts=counts,
            ingested_doc_ids=doc_ids,
            generation_provider=app_settings.generation_provider,
            uploads_enabled=app_settings.uploads_enabled,
        )

    @app.get("/collections", response_model=CollectionsResponse)
    def list_collections(
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> CollectionsResponse:
        app_settings: Settings = request.app.state.settings
        pool = getattr(request.app.state, "pool", None)
        if pool is None:
            return CollectionsResponse(
                uploads_enabled=app_settings.uploads_enabled,
                default_collection=app_settings.default_collection,
                collections=[],
            )

        doc_counts: dict[str, int] = {}
        chunk_counts: dict[str, dict[str, int]] = {}
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT collection, COUNT(*) FROM documents "
                "GROUP BY collection ORDER BY collection;"
            )
            for col_name, count in cur.fetchall():
                doc_counts[str(col_name)] = int(count)
            cur.execute(
                "SELECT collection, strategy, COUNT(*) FROM chunks GROUP BY collection, strategy;"
            )
            for col_name, strat, count in cur.fetchall():
                chunk_counts.setdefault(str(col_name), {"fixed": 0, "structure": 0})[str(strat)] = (
                    int(count)
                )

        summaries = [
            CollectionSummary(
                name=col_name,
                doc_count=doc_counts[col_name],
                chunk_counts=chunk_counts.get(col_name, {"fixed": 0, "structure": 0}),
            )
            for col_name in sorted(doc_counts)
            if principal.can_read(col_name)
        ]
        return CollectionsResponse(
            uploads_enabled=app_settings.uploads_enabled,
            default_collection=app_settings.default_collection,
            collections=summaries,
        )

    @app.post(
        "/collections/{name}/documents", response_model=UploadDocumentsResponse, status_code=201
    )
    async def upload_documents(
        request: Request,
        name: str,
        principal: Principal = Depends(get_principal),
    ) -> UploadDocumentsResponse:
        app_settings: Settings = request.app.state.settings
        if not app_settings.uploads_enabled:
            raise HTTPException(
                status_code=403,
                detail="Uploads are disabled (UPLOADS_ENABLED=false).",
            )

        col = _validate_collection_or_422(name)
        request.state.audit["collection"] = col
        if app_settings.auth_mode == "api_key":
            require_collection_write(principal, col)
        elif col == app_settings.default_collection:
            raise HTTPException(
                status_code=403,
                detail=f"Collection {col!r} is read-only.",
            )

        pool = getattr(request.app.state, "pool", None)
        embedder = getattr(request.app.state, "embedder", None)
        if pool is None or embedder is None:
            raise HTTPException(status_code=503, detail="Database or embedder is not initialized.")

        ctype = (request.headers.get("content-type") or "").lower()
        items: list[UploadedItem] = []
        explicit_title: str | None = None
        strategies = ["fixed", "structure"]

        try:
            if ctype.startswith("multipart/form-data"):
                max_body = min(
                    app_settings.max_upload_bytes * app_settings.max_collection_files,
                    app_settings.max_upload_bytes * 10 + 1024 * 1024,
                )
                body = await read_request_body_limited(request, max_body)
                fields, items = await run_in_threadpool(
                    parse_multipart_form, request.headers.get("content-type", ""), body
                )
                if "title" in fields and fields["title"]:
                    explicit_title = fields["title"][0]
                if "strategy" in fields and fields["strategy"]:
                    strategies = _resolve_strategies(fields["strategy"][0])
                for raw_url in fields.get("url", []):
                    clean_url = raw_url.strip()
                    if clean_url:
                        data, final_url, fetched_ctype = await run_in_threadpool(
                            fetch_url_safely,
                            clean_url,
                            timeout_seconds=app_settings.url_fetch_timeout_seconds,
                            max_bytes=app_settings.max_upload_bytes,
                        )
                        items.append(
                            UploadedItem(
                                filename=None,
                                content_type=fetched_ctype,
                                data=data,
                                source_url=final_url,
                            )
                        )
            elif ctype.startswith("application/json"):
                body = await read_request_body_limited(request, app_settings.max_upload_bytes)
                try:
                    payload = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise HTTPException(
                        status_code=400, detail=f"Invalid JSON payload: {exc}"
                    ) from exc

                if not isinstance(payload, dict):
                    raise HTTPException(status_code=422, detail="JSON body must be an object.")

                if "strategy" in payload and payload["strategy"] is not None:
                    strategies = _resolve_strategies(str(payload["strategy"]))
                if isinstance(payload.get("title"), str):
                    explicit_title = payload["title"]

                if isinstance(payload.get("url"), str) and payload["url"].strip():
                    data, final_url, fetched_ctype = await run_in_threadpool(
                        fetch_url_safely,
                        payload["url"].strip(),
                        timeout_seconds=app_settings.url_fetch_timeout_seconds,
                        max_bytes=app_settings.max_upload_bytes,
                    )
                    items.append(
                        UploadedItem(
                            filename=None,
                            content_type=fetched_ctype,
                            data=data,
                            source_url=final_url,
                        )
                    )
                elif isinstance(payload.get("text"), str):
                    raw_fmt = str(payload.get("format") or "txt").strip().lower()
                    if raw_fmt not in {"txt", "text", "md", "markdown", "html", "htm"}:
                        raise UnsupportedFileTypeError(f"Unsupported text format: {raw_fmt!r}")
                    text_bytes = payload["text"].encode("utf-8")
                    ctype_map = {
                        "txt": "text/plain",
                        "text": "text/plain",
                        "md": "text/markdown",
                        "markdown": "text/markdown",
                        "html": "text/html",
                        "htm": "text/html",
                    }
                    ext_map = {
                        "txt": "note.txt",
                        "text": "note.txt",
                        "md": "note.md",
                        "markdown": "note.md",
                        "html": "note.html",
                        "htm": "note.html",
                    }
                    items.append(
                        UploadedItem(
                            filename=ext_map[raw_fmt],
                            content_type=ctype_map[raw_fmt],
                            data=text_bytes,
                        )
                    )
                else:
                    raise HTTPException(
                        status_code=422,
                        detail="JSON body must provide either 'url' or 'text'.",
                    )
            else:
                raise HTTPException(
                    status_code=415,
                    detail="Content-Type must be multipart/form-data or application/json.",
                )

            if not items:
                raise HTTPException(status_code=422, detail="No files or URL provided.")
            if len(items) > app_settings.max_collection_files:
                raise SizeLimitError(
                    f"Upload count ({len(items)}) exceeds max_collection_files "
                    f"({app_settings.max_collection_files})."
                )

            ingest_scrubber = (
                request.app.state.pii_scrubber
                if (app_settings.pii_scrub_enabled and app_settings.pii_scrub_ingest)
                else None
            )

            def _ingest_and_count() -> tuple[list[IngestedDocumentSummary], int, dict[str, int]]:
                ingested_list: list[IngestedDocumentSummary] = []
                with pool.connection() as conn:
                    for item in items:
                        summary = ingest_single_document(
                            conn,
                            collection=col,
                            data=item.data,
                            embedder=embedder,
                            settings=app_settings,
                            filename=item.filename,
                            content_type=item.content_type,
                            source_url=item.source_url,
                            explicit_title=explicit_title if len(items) == 1 else None,
                            strategies=strategies,
                            scrubber=ingest_scrubber,
                        )
                        ingested_list.append(IngestedDocumentSummary(**summary))

                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT COUNT(*) FROM documents WHERE collection = %s;",
                            (col,),
                        )
                        total_docs_val = int(cur.fetchone()[0])
                        cur.execute(
                            "SELECT strategy, COUNT(*) FROM chunks "
                            "WHERE collection = %s GROUP BY strategy;",
                            (col,),
                        )
                        total_chunks_val = {row[0]: int(row[1]) for row in cur.fetchall()}
                return ingested_list, total_docs_val, total_chunks_val

            ingested, total_docs, total_chunks = await run_in_threadpool(_ingest_and_count)

            return UploadDocumentsResponse(
                collection=col,
                ingested=ingested,
                total_documents=total_docs,
                total_chunks=total_chunks,
            )
        except SizeLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except SSRFBlockedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except URLFetchError as exc:
            status_code = 504 if "timed out" in str(exc).lower() else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except ExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/collections/{name}", response_model=DeleteCollectionResponse)
    def delete_collection(
        request: Request,
        name: str,
        principal: Principal = Depends(get_principal),
    ) -> DeleteCollectionResponse:
        app_settings: Settings = request.app.state.settings
        if not app_settings.uploads_enabled:
            raise HTTPException(
                status_code=403,
                detail="Uploads are disabled (UPLOADS_ENABLED=false).",
            )
        col = _validate_collection_or_422(name)
        request.state.audit["collection"] = col
        if app_settings.auth_mode == "api_key":
            require_collection_write(principal, col)
        elif col == app_settings.default_collection:
            raise HTTPException(
                status_code=403,
                detail=f"Collection {col!r} cannot be deleted.",
            )
        pool = getattr(request.app.state, "pool", None)
        if pool is None:
            raise HTTPException(status_code=503, detail="Database pool is not initialized.")

        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE collection = %s;", (col,))
            deleted = cur.rowcount
            conn.commit()
        return DeleteCollectionResponse(collection=col, deleted_documents=int(deleted))

    @app.get("/search", response_model=SearchResponse)
    def search(
        request: Request,
        q: str = Query(..., min_length=1, max_length=2000, description="Search query text"),
        collection: str = Query(
            default=cfg.default_collection, description="Collection namespace to search"
        ),
        k: int = Query(default=cfg.default_top_k, ge=1, le=cfg.max_top_k),
        mode: Literal["vector", "bm25", "hybrid"] = Query(default=cfg.default_search_mode),
        strategy: Literal["fixed", "structure"] = Query(default=cfg.default_strategy),
        principal: Principal = Depends(get_principal),
    ) -> SearchResponse:
        request.state.audit["raw_query"] = q
        request.state.audit["query_sha256"] = query_sha256(q)
        col = _validate_collection_or_422(collection)
        request.state.audit["collection"] = col
        require_collection_read(principal, col)

        hits, latency_ms = _run_retrieval(
            request=request,
            query=q,
            collection=col,
            k=k,
            mode=mode,
            strategy=strategy,
        )
        request.state.audit["retrieved_doc_ids"] = _dedupe_doc_ids(hits)
        return SearchResponse(
            query=q,
            collection=col,
            mode=mode,
            strategy=strategy,
            k=k,
            latency_ms=latency_ms,
            results=[SearchHit(**hit) for hit in hits],
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        request: Request,
        body: AskRequest,
        principal: Principal = Depends(get_principal),
    ) -> AskResponse:
        app_settings: Settings = request.app.state.settings
        request.state.audit["raw_query"] = body.query
        request.state.audit["query_sha256"] = query_sha256(body.query)
        col = _validate_collection_or_422(body.collection)
        request.state.audit["collection"] = col
        require_collection_read(principal, col)

        if app_settings.generation_provider == "none":
            raise HTTPException(
                status_code=501,
                detail=(
                    "Answer generation is disabled (GENERATION_PROVIDER=none). "
                    "Use GET /search for retrieval, or configure "
                    "GENERATION_PROVIDER=openai-compatible."
                ),
            )

        hits, _ = await run_in_threadpool(
            _run_retrieval,
            request=request,
            query=body.query,
            collection=col,
            k=body.k,
            mode=body.mode,
            strategy=body.strategy,
        )
        request.state.audit["retrieved_doc_ids"] = _dedupe_doc_ids(hits)

        if app_settings.generation_provider == "extractive":
            agent: GroundedAgent = request.app.state.grounded_agent
            result = await run_in_threadpool(agent.answer, body.query, hits)
            return AskResponse(
                query=body.query,
                collection=col,
                answer=result.answer,
                mode=body.mode,
                strategy=body.strategy,
                sources=[SearchHit(**hit) for hit in hits],
                refused=result.refused,
                citations=result.citations,
            )

        try:
            answer = await generate_answer(body.query, hits, app_settings)
        except GenerationDisabledError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except GenerationConfigError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return AskResponse(
            query=body.query,
            collection=col,
            answer=answer,
            mode=body.mode,
            strategy=body.strategy,
            sources=[SearchHit(**hit) for hit in hits],
        )

    @app.get("/audit")
    def read_audit(
        request: Request,
        tenant_id: str | None = Query(default=None),
        collection: str | None = Query(default=None),
        action: str | None = Query(default=None),
        status: int | None = Query(default=None),
        request_id: str | None = Query(default=None),
        since: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        app_settings: Settings = request.app.state.settings
        if app_settings.auth_mode == "off":
            raise HTTPException(
                status_code=403,
                detail="Audit log requires AUTH_MODE=api_key.",
            )
        principal = get_principal(request)
        if principal.is_admin:
            scope_tenant = tenant_id
            tenant_scope = tenant_id or "all"
        else:
            if tenant_id is not None and tenant_id != principal.tenant_id:
                raise HTTPException(
                    status_code=403,
                    detail="Cannot query audit records for another tenant.",
                )
            scope_tenant = principal.tenant_id
            tenant_scope = principal.tenant_id

        if since is not None:
            try:
                parse_since(since)
            except ValueError as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid 'since' timestamp: {exc}"
                ) from exc

        store = _get_audit_store(request.app)
        records = store.query(
            tenant_id=scope_tenant,
            collection=collection,
            action=action,
            status=status,
            request_id=request_id,
            since=since,
            limit=limit,
        )
        return {
            "tenant_scope": tenant_scope,
            "count": len(records),
            "records": [rec.to_dict() for rec in records],
        }

    @app.get("/audit/verify")
    def verify_audit(request: Request) -> dict[str, Any]:
        app_settings: Settings = request.app.state.settings
        if app_settings.auth_mode == "off":
            raise HTTPException(
                status_code=403,
                detail="Audit log requires AUTH_MODE=api_key.",
            )
        principal = get_principal(request)
        require_admin(principal)
        store = _get_audit_store(request.app)
        return store.verify_chain()

    @app.get("/metrics-lite")
    def metrics_lite(request: Request) -> dict[str, object]:
        m = request.app.state.metrics
        total_req = int(m["total_search_requests"])
        mean_ms = round(m["total_latency_ms"] / total_req, 3) if total_req > 0 else 0.0
        return {
            "uptime_seconds": round(time.time() - request.app.state.started_at, 2),
            "total_search_requests": total_req,
            "mean_search_latency_ms": mean_ms,
            "requests_by_mode_strategy": dict(m["by_mode_strategy"]),
        }

    return app


app = create_app()
