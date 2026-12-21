CREATE SCHEMA IF NOT EXISTS lab11;

-- The product page: one product plus an aggregate over its reviews. This is the query we cache.
CREATE TABLE IF NOT EXISTS lab11.products (
    id integer PRIMARY KEY,
    name text NOT NULL,
    category text NOT NULL,
    price numeric(10, 2) NOT NULL CHECK (price >= 0),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS lab11.reviews (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_id integer NOT NULL REFERENCES lab11.products (id),
    rating smallint NOT NULL CHECK (rating BETWEEN 1 AND 5),
    body text NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_product_idx ON lab11.reviews (product_id);

-- Time series, two layouts of the same readings.
-- 1. One plain table with a B-tree on ts.
CREATE TABLE IF NOT EXISTS lab11.readings_flat (
    ts timestamptz NOT NULL,
    device text NOT NULL,
    temperature double precision NOT NULL
);
CREATE INDEX IF NOT EXISTS readings_flat_ts_idx ON lab11.readings_flat (ts);

-- 2. Partitioned by day (what a time-series extension automates) with a BRIN index:
--    one summary (min/max ts) per 128 pages instead of one entry per row.
CREATE TABLE IF NOT EXISTS lab11.readings (
    ts timestamptz NOT NULL,
    device text NOT NULL,
    temperature double precision NOT NULL
) PARTITION BY RANGE (ts);
CREATE TABLE IF NOT EXISTS lab11.readings_d1 PARTITION OF lab11.readings
    FOR VALUES FROM ('2026-12-01') TO ('2026-12-02');
CREATE TABLE IF NOT EXISTS lab11.readings_d2 PARTITION OF lab11.readings
    FOR VALUES FROM ('2026-12-02') TO ('2026-12-03');
CREATE TABLE IF NOT EXISTS lab11.readings_d3 PARTITION OF lab11.readings
    FOR VALUES FROM ('2026-12-03') TO ('2026-12-04');
CREATE INDEX IF NOT EXISTS readings_ts_brin ON lab11.readings USING brin (ts) WITH (pages_per_range = 32);

-- Interactions for the recommender (user viewed or bought item).
CREATE TABLE IF NOT EXISTS lab11.interactions (
    user_id text NOT NULL,
    item_id text NOT NULL,
    ts integer NOT NULL,
    PRIMARY KEY (user_id, item_id)
);
CREATE INDEX IF NOT EXISTS interactions_item_idx ON lab11.interactions (item_id);
