from pathlib import Path
from tempfile import mkdtemp
from unittest import TestCase

from publish_metrics import metric_values


class MetricsPublicationTests(TestCase):
    def test_reads_the_selected_model_and_test_metrics_for_the_run(self):
        run = Path(mkdtemp(prefix="churn-metrics-")) / "run-id"
        run.mkdir()
        (run / "metrics.json").write_text(
            '{"validation":{"selected_model":"xgboost_base","threshold":0.12},'
            '"test":{"count":100,"positive_count":5,"average_precision":0.21,'
            '"roc_auc":0.71,"f1":0.28,"precision_at_5_percent":0.29}}',
            encoding="utf-8",
        )

        self.assertEqual(
            metric_values(run), ("run-id", "xgboost_base", 0.12, 100, 5, 0.21, 0.71, 0.28, 0.29)
        )
