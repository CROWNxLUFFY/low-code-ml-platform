import base64
import io
import json
import os
import unittest
from unittest.mock import patch
import pandas as pd
from app import app
from data import read_csv, sample, InputError
from engine import train, predict


EXAMPLES = {
    "classification": ("Churn", ["MonthlyVisits", "TenureMonths", "MonthlySpend", "Plan"]),
    "regression": ("PriceIndex", ["AreaSqFt", "Rooms", "AgeYears", "Zone"]),
    "clustering": (None, ["AnnualSpend", "Orders", "AverageBasket"]),
}


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.env = patch.dict(os.environ, {"MODEL_SIGNING_KEY": "a-test-key-not-for-production-123456789"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def train_example(self, task, model="Compare automatically"):
        target, features = EXAMPLES[task]
        r = self.client.post("/api/train", data={
            "dataset": (io.BytesIO(sample(task)), "sample.csv"),
            "config": json.dumps({"task": task,"target": target,"features": features,
                                  "model": model,"clusters": 3})})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:500])
        return r.json

    def prediction(self, raw_model, raw_csv):
        return self.client.post("/api/predict", data={
            "model": (io.BytesIO(raw_model), "x.mlmodel"),
            "dataset": (io.BytesIO(raw_csv), "new.csv")})

    def test_ui_and_security_headers(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"ML Studio", r.data)
        self.assertIn("default-src 'self'", r.headers["Content-Security-Policy"])
        for path in ("/app.js", "/styles.css"):
            with self.client.get(path) as asset:
                self.assertEqual(asset.status_code, 200)
        self.assertEqual(self.client.get("/api/health").json["status"], "ok")

    def test_csv_validation_and_profile(self):
        for raw in [b"a,a\n1,2", b"a,b\n1,2,3", b"a,b\n", b"bad\x00data", b'col\n"unterminated']:
            with self.subTest(raw=raw):
                with self.assertRaises(InputError):
                    read_csv(raw)
        r = self.client.post("/api/profile", data={"dataset": (io.BytesIO(b"id,val\n001,\n001,\n002,3\n"), "x.csv")})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["missing"], 2)
        self.assertEqual(r.json["duplicates"], 1)
        self.assertEqual(r.json["preview"][0][0], "001")

    def test_all_tasks_round_trip(self):
        for task in EXAMPLES:
            with self.subTest(task=task):
                result = self.train_example(task)
                self.assertTrue(result["artifact"], result["warnings"])
                raw = base64.b64decode(result["artifact"])
                p = self.prediction(raw, sample(task))
                self.assertEqual(p.status_code, 200, p.json)
                self.assertEqual(p.json["rows"], 240)
                self.assertIn("Cluster" if task == "clustering" else "Prediction", p.json["headers"])
                if task != "clustering":
                    self.assertEqual(len(result["comparison"]), 3)
                    self.assertEqual(result["train_rows"] + result["test_rows"], 240)
                else:
                    self.assertEqual(sum(x["rows"] for x in result["details"]["sizes"]), 240)

    def test_every_manual_supervised_model_exports(self):
        for task, models in {"classification": ["Random Forest","Decision Tree","Logistic Regression"],
                             "regression": ["Random Forest","Linear Regression","Ridge Regression"]}.items():
            for model in models:
                with self.subTest(task=task, model=model):
                    report = self.train_example(task, model)
                    self.assertTrue(report["artifact"], report["warnings"])
                    self.assertEqual(report["model"], model)
                    self.assertEqual(len(report["comparison"]), 1)
                    p = self.prediction(base64.b64decode(report["artifact"]), sample(task))
                    self.assertEqual(p.status_code, 200, p.json)

    def test_tamper_pickle_and_schema_rejection(self):
        raw = base64.b64decode(self.train_example("classification")["artifact"])
        for artifact in [b"not-a-model", raw[:-1] + bytes([raw[-1] ^ 1])]:
            p = self.prediction(artifact, sample("classification"))
            self.assertEqual(p.status_code, 400)
        with patch.dict(os.environ, {"MODEL_SIGNING_KEY": "different-key-for-other-deployment-12345"}):
            self.assertEqual(self.prediction(raw, sample("classification")).status_code, 400)
        self.assertEqual(self.prediction(raw,b"Plan\nBasic\n").status_code,400)
        self.assertEqual(self.prediction(raw,b"MonthlyVisits,TenureMonths,MonthlySpend,Plan\nwrong,12,40,Basic\n").status_code,400)
        p = self.prediction(raw,b"MonthlySpend,TenureMonths,MonthlyVisits,Plan,Note\n,12,8,NewPlan,=1+1\n")
        self.assertEqual(p.status_code,200,p.json)
        self.assertEqual(p.json["rows"],1)
        self.assertIn("'=1+1", p.json["csv"])

    def test_invalid_target_clusters_and_limits(self):
        df = read_csv(sample("classification"))
        with self.assertRaises(InputError):
            train(df, {"task":"classification","target":"Churn","features":["Churn"]})
        df.loc[0,"Churn"] = None
        with self.assertRaises(InputError):
            train(df, {"task":"classification","target":"Churn","features":["Plan"]})
        with self.assertRaises(InputError):
            train(read_csv(sample("clustering")), {"task":"clustering","features":["Orders"],"clusters":30})
        with self.assertRaises(InputError):
            train(read_csv(b"a,b\n1,2\n2,3\n"), {"task":"clustering","features":["a"]})
        with self.assertRaises(InputError):
            read_csv(b"a\n" + b"1\n"*10001)

    def test_train_only_imputation_and_input_preservation(self):
        df = read_csv(sample("classification"))
        df.loc[0,"MonthlySpend"] = None
        r, bundle = train(df, {"task":"classification","model":"Logistic Regression",
                               "target":"Churn","features":EXAMPLES["classification"][1]})
        self.assertEqual(r["test_rows"],48)
        incoming = read_csv(b"Plan,MonthlySpend,MonthlyVisits,TenureMonths,Prediction\nUnknown,,2,11,existing\n")
        result, name = predict(bundle,incoming)
        self.assertEqual(name,"Prediction_new")
        self.assertEqual(result.loc[0,"Prediction"],"existing")
        self.assertIn(result.loc[0,name],["Yes","No"])

    def test_no_production_key_still_evaluates(self):
        with patch.dict(os.environ, {"MODEL_SIGNING_KEY":"", "ML_REQUIRE_SIGNING_KEY":"1"}):
            rpt=self.train_example("regression")
            self.assertIsNone(rpt["artifact"])
            self.assertTrue(any("MODEL_SIGNING_KEY" in w for w in rpt["warnings"]))
            self.assertFalse(self.client.get("/api/health").json["model_export"])

    def test_cross_site_and_malformed_config(self):
        r=self.client.post("/api/profile",headers={"Sec-Fetch-Site":"cross-site"})
        self.assertEqual(r.status_code,403)
        for config in ["[]","not-json"]:
            r=self.client.post("/api/train",data={"dataset":(io.BytesIO(sample("regression")),"a.csv"),"config":config})
            self.assertEqual(r.status_code,400)


if __name__=="__main__":
    unittest.main()
