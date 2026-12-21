-- Deterministic data: 20,000 products, 200,000 reviews, 3 days of readings from 40 devices
-- every 10 seconds (1,036,800 rows in each layout). Takes a few seconds.
TRUNCATE lab11.reviews, lab11.products, lab11.readings, lab11.readings_flat;

INSERT INTO lab11.products (id, name, category, price)
SELECT g, 'product-' || g,
       (ARRAY['laptops', 'phones', 'audio', 'gaming', 'kitchen', 'books'])[1 + g % 6],
       round((10 + (g * 37) % 990)::numeric, 2)
FROM generate_series(0, 19999) AS g;

INSERT INTO lab11.reviews (product_id, rating, body)
SELECT (g * 7919) % 20000, 1 + (g * 31) % 5, repeat('review text ', 1 + g % 8)
FROM generate_series(1, 200000) AS g;

INSERT INTO lab11.readings_flat (ts, device, temperature)
SELECT timestamptz '2026-12-01 00:00:00+00' + make_interval(secs => s),
       'dev-' || lpad(d::text, 3, '0'),
       round((20 + 3 * sin(s / 3600.0 + d) + (d % 5) * 0.4)::numeric, 1)
FROM generate_series(0, 3 * 86400 - 10, 10) AS s, generate_series(0, 39) AS d
ORDER BY 1, 2;                 -- arrival order: BRIN depends on it

INSERT INTO lab11.readings SELECT * FROM lab11.readings_flat ORDER BY ts, device;

-- VACUUM also summarizes the BRIN ranges of rows inserted after the index was created.
VACUUM (ANALYZE) lab11.products, lab11.reviews, lab11.readings_flat,
    lab11.readings_d1, lab11.readings_d2, lab11.readings_d3;
