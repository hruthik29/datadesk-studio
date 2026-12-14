-- Enable pgvector extension in the datadesk database
\connect datadesk;
CREATE EXTENSION IF NOT EXISTS vector;
