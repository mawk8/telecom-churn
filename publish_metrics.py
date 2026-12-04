"""Run the pipeline and publish its aggregate test metrics to PostgreSQL."""

import json
import subprocess
import sys
from pathlib import Path


def metric_values(run):
    with (run / "metrics.json").open(encoding="utf-8") as source:
        metrics = json.load(source)
    validation = metrics["validation"]
    test = metrics["test"]
    return (
        run.name,
        validation["selected_model"],
        validation["threshold"],
        test["count"],
        test["positive_count"],
        test["average_precision"],
        test["roc_auc"],
        test["f1"],
        test["precision_at_5_percent"],
    )


def publish_metrics(run):
    import psycopg

    with psycopg.connect(connect_timeout=10) as connection:
        connection.execute(
            """INSERT INTO public.churn_runs (
                run_id, selected_model, threshold, test_count, positive_count,
                average_precision, roc_auc, f1, precision_at_5_percent
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO NOTHING""",
            metric_values(run),
        )


def main():
    run_path = subprocess.check_output(
        [sys.executable, "-m", "run_pipeline", *sys.argv[1:]], text=True
    ).strip()
    publish_metrics(Path(run_path))
    print(run_path)


if __name__ == "__main__":
    main()
