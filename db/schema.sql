CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE tenants (
  id   text PRIMARY KEY,
  name text NOT NULL
);

CREATE TABLE documents (
  id          serial PRIMARY KEY,
  tenant_id   text NOT NULL REFERENCES tenants(id),
  title       text NOT NULL,
  source_url  text,
  published   date
);

CREATE TABLE chunks (
  id           serial PRIMARY KEY,
  tenant_id    text NOT NULL REFERENCES tenants(id),
  document_id  int  NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page         int,
  chunk_index  int,
  content      text NOT NULL,
  embedding    vector(1024),
  tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

-- 检索时几乎都会按租户过滤，所以先建租户索引
CREATE INDEX chunks_tenant_idx ON chunks (tenant_id);

-- 全文检索索引，第4周做混合检索时用
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);

-- 向量索引：数据量小的时候不建也够快，等导入完数据再建
-- CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

INSERT INTO tenants (id, name) VALUES
  ('tenant_trials',  'Clinical Trials Co.'),
  ('tenant_devices', 'Medical Devices Co.'),
  ('tenant_safety',  'Drug Safety Co.');