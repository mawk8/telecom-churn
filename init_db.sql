CREATE TABLE IF NOT EXISTS public.churn_runs (
    run_id text PRIMARY KEY,
    selected_model text NOT NULL,
    threshold double precision NOT NULL,
    test_count bigint NOT NULL,
    positive_count bigint NOT NULL,
    average_precision double precision NOT NULL,
    roc_auc double precision NOT NULL,
    f1 double precision NOT NULL,
    precision_at_5_percent double precision NOT NULL,
    published_at timestamptz NOT NULL DEFAULT now()
);
