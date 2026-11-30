import unittest
import pandas as pd
from src.ingestion.generate_data import generate_sample_datasets
from src.ingestion.pipeline import DataIngestionPipeline
from src.genomics.variant_analyzer import VariantAnalyzer
from src.statistics.analyzer import ClinicalGenomicStats
from src.ml.model import PrognosticRiskModel

class TestGenomicClinicalPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clin, cls.vars_df = generate_sample_datasets(seed=101, n_patients=150)

    def test_01_ingestion_qc_filters(self):
        bad_row = self.vars_df.iloc[[0]].copy()
        bad_row["read_depth"] = 5
        dirty_vars = pd.concat([self.vars_df, bad_row], ignore_index=True)

        etl = DataIngestionPipeline()
        c_clean = etl.validate_and_clean_clinical(self.clin)
        v_clean = etl.validate_and_clean_variants(dirty_vars, set(c_clean["patient_id"]))

        self.assertEqual(len(c_clean), 150)
        self.assertTrue((v_clean["read_depth"] >= 20).all())
        self.assertTrue((v_clean["ref"] != v_clean["alt"]).all())

    def test_02_acmg_classification_and_aggregation(self):
        va = VariantAnalyzer()
        annot = va.annotate_variants(self.vars_df)
        self.assertIn("acmg_tier", annot.columns)
        valid_tiers = {"Tier I-A (Actionable)", "Tier II-C (Clinical)", "Tier III (VUS)", "Tier IV (Benign)"}
        self.assertTrue(set(annot["acmg_tier"]).issubset(valid_tiers))

        summary = va.summarize_patient_genomics(annot, self.clin["patient_id"])
        self.assertEqual(len(summary), len(self.clin))
        self.assertIn("mut_TP53", summary.columns)

    def test_03_statistical_enrichment_and_km(self):
        va = VariantAnalyzer()
        summary = va.summarize_patient_genomics(va.annotate_variants(self.vars_df), self.clin["patient_id"])
        fisher_res = ClinicalGenomicStats.gene_outcome_fisher_tests(self.clin, summary)
        self.assertIn("fdr_q_value", fisher_res.columns)
        self.assertTrue(((fisher_res["p_value"] >= 0) & (fisher_res["p_value"] <= 1)).all())

        km = ClinicalGenomicStats.kaplan_meier_estimator(
            self.clin["overall_survival_months"].values, self.clin["event_observed"].values
        )
        self.assertEqual(km["survival_prob"].iloc[0], 1.0)
        self.assertTrue(km["survival_prob"].is_monotonic_decreasing)

    def test_04_ml_pipeline_training_and_inference(self):
        va = VariantAnalyzer()
        summary = va.summarize_patient_genomics(va.annotate_variants(self.vars_df), self.clin["patient_id"])
        model = PrognosticRiskModel(random_state=42)
        merged = model.prepare_features(self.clin, summary)
        metrics = model.train_and_validate(merged)

        self.assertGreater(metrics["cv_roc_auc_mean"], 0.60)
        self.assertLessEqual(metrics["holdout_brier_score"], 0.50)
        preds = model.predict_cohort(merged)
        self.assertEqual(len(preds), len(self.clin))
        self.assertTrue(set(preds["risk_tier"]).issubset({"Low", "Intermediate", "High"}))

if __name__ == "__main__":
    unittest.main(verbosity=2)
