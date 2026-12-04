# Deployment Guide (Fly.io, Cloud Run, Supabase sections: NOT Executed / Untested)

> [!NOTE]
> The Render Free + Neon Free path (`Dockerfile.render`, `render.yaml`) HAS been deployed and measured; see "Live demo" in the README. The Fly.io, Cloud Run and Supabase sections below remain untested.

> [!WARNING]
> None of the cloud deployment commands below have been executed or verified against live Fly.io, Google Cloud Run, or Supabase accounts. They are provided as reference manifests and commands with the exact resource minimums required by `BAAI/bge-small-en-v1.5` + CPU PyTorch.

---

## Resource Requirements

- **Memory:** At least **2 GiB RAM** (`--memory=2Gi` / `2048mb`). CPU PyTorch + `sentence-transformers` + `BAAI/bge-small-en-v1.5` + FastAPI use ~650–900 MB RSS under load; 512 MB or 1 GiB instances risk OOM kills.
- **Workers:** Keep `UVICORN_WORKERS=1` unless you scale RAM proportionally (each worker loads its own model copy).
- **Database:** PostgreSQL 16 with the `pgvector` (`vector`) extension enabled.
- **Model baking:** `Dockerfile` pre-bakes `BAAI/bge-small-en-v1.5` into `/opt/models/bge-small-en-v1.5` and sets `HF_HUB_OFFLINE=1`, so cloud containers start with zero outbound HuggingFace downloads.

---

## Option 1: Fly.io (`fly.toml` + Managed Postgres or Supabase)

A starter [fly.toml](fly.toml) is included (`shared-cpu-2x`, `2048mb` RAM, `min_machines_running = 1`).

1. **Provision PostgreSQL with pgvector:**
   - Either create a Supabase project (recommended for managed `pgvector`, see Step 1 of Option 2) or a Fly Postgres cluster (`fly postgres create`) and enable the extension:
     ```sql
     CREATE EXTENSION IF NOT EXISTS vector;
     ```
2. **Initialize Fly app without deploying yet:**
   ```bash
   fly launch --no-deploy --copy-config
   ```
3. **Set secrets (never commit `DATABASE_URL` or API keys):**
   ```bash
   fly secrets set DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require"
   # Optional only if enabling POST /ask:
   # fly secrets set GENERATION_PROVIDER="openai-compatible" GENERATION_BASE_URL="https://api.openai.com/v1" GENERATION_MODEL="gpt-4o-mini" GENERATION_API_KEY="sk-..."
   ```
4. **Deploy the API:**
   ```bash
   fly deploy
   ```
5. **Run one-off corpus ingestion against the remote database:**
   ```bash
   DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require" \
     python -m app.ingest --strategy all
   ```

---

## Option 2: Google Cloud Run + Supabase (`pgvector`)

1. **Enable `pgvector` in Supabase:**
   - Create a Supabase project and open the SQL Editor:
     ```sql
     CREATE EXTENSION IF NOT EXISTS vector;
     ```
   - Copy the direct (Session mode, port `5432` or direct DB host) Postgres connection URI, not the transaction pooler if using `SET LOCAL` / prepared statements, or disable prepared statements in `psycopg` if using PgBouncer transaction pooling.
2. **Build and push the container image to Artifact Registry:**
   ```bash
   export PROJECT_ID="your-gcp-project"
   export REGION="us-east1"
   export SERVICE="rag-eval-service"

   gcloud artifacts repositories create rag-eval \
     --repository-format=docker \
     --location="${REGION}"

   gcloud builds submit \
     --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/rag-eval/${SERVICE}:latest"
   ```
3. **Store `DATABASE_URL` in Secret Manager (never pass raw credentials in flags):**
   ```bash
   printf '%s' "postgresql://postgres:PASSWORD@db.PROJECT.supabase.co:5432/postgres?sslmode=require" | \
     gcloud secrets create rag-database-url --data-file=-
   ```
4. **Deploy to Cloud Run (>= 2 GiB RAM, `min-instances=1` to avoid cold-start model load penalty):**
   ```bash
   gcloud run deploy "${SERVICE}" \
     --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/rag-eval/${SERVICE}:latest" \
     --region "${REGION}" \
     --platform managed \
     --allow-unauthenticated \
     --port 8000 \
     --cpu 2 \
     --memory 2Gi \
     --min-instances 1 \
     --max-instances 3 \
     --concurrency 8 \
     --timeout 60 \
     --set-env-vars "UVICORN_WORKERS=1,DEFAULT_STRATEGY=structure,DEFAULT_SEARCH_MODE=hybrid,GENERATION_PROVIDER=none,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" \
     --set-secrets "DATABASE_URL=rag-database-url:latest"
   ```
5. **Ingest corpus into Supabase from your workstation or a Cloud Run Job:**
   ```bash
   DATABASE_URL="postgresql://postgres:PASSWORD@db.PROJECT.supabase.co:5432/postgres?sslmode=require" \
     python -m app.ingest --strategy all
   ```
