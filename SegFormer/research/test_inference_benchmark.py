from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scipy import stats
import inference_benchmark as b


class InferenceBenchmarkTests(unittest.TestCase):
    def test_frozen_holdout_join_detects_changed_csv(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            records,results,hashes=[],[],[]
            for seed in b.SEEDS:
                for model in b.MODELS:
                    folder=f"{model}/seed_{seed:03d}"
                    path=root/folder/"holdout_result.json"
                    path.parent.mkdir(parents=True)
                    frozen=dict(model=model,seed=seed,folder=folder,checkpoint="fixture",
                                weights_sha256="weight",checkpoint_config_sha256="config",input_spec_sha256="spec",
                                threshold=.1)
                    records.append(frozen)
                    metrics=dict.fromkeys(b.METRICS,.9) | dict(regions=0,detected_regions=0,missed_regions=0,tp=0,fp=0,fn=0,tn=0)
                    b.atomic(path,dict(freeze_sha256="placeholder",threshold=.1,metrics=metrics,regions=[]))
            b.atomic(root/"frozen_manifest.json",dict(runs=records))
            seal=b.sha(root/"frozen_manifest.json")
            b.atomic(root/"freeze_seal.json",dict(sha256=seal))
            b.atomic(root/"execution.json",dict(state="completed"))
            from multiseed import data_row
            for r in records:
                relative=r["folder"]+"/holdout_result.json"
                path=root/relative
                result=b.read(path)
                b.atomic(path,dict(result,freeze_sha256=seal))
                digest=b.sha(path)
                hashes.append(digest)
                b.atomic(path.with_name("status.json"),dict(state="completed",test_result_sha256=digest))
                results.append(data_row(r["model"],r["seed"],result["metrics"],[],relative))
            analysis=root/"statistical_analysis"
            analysis.mkdir()
            b.atomic(analysis/"report_inputs.json",dict(freeze_sha256=seal,splits=dict(test=hashes)))
            csv=analysis/"test_per_seed.csv"
            b.table(csv,results)
            with patch.object(b,"FREEZE",seal),patch("multiseed.verify_freeze"):
                self.assertEqual(len(b.source_inputs(root)[1]),30)
                csv.unlink()
                results[0]["iou"]=.8
                b.table(csv,results)
                with self.assertRaisesRegex(ValueError,"CSV differs"):
                    b.source_inputs(root)

    def test_schedule_is_unique_and_interleaves(self):
        cases=list(b.schedule())
        self.assertEqual(len({(c["seed"],c["model"],c["batch"]) for c in cases}),60)
        self.assertEqual([(cases[i]["model"],cases[i]["batch"]) for i in (0,6,12)],
                         [("rgb",1),("early_fusion",2),("sssa",1)])

    def test_resume_detects_changed_sample_or_identity(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"sample.json"
            payload=dict(latency=[1.0]*b.TIMED)
            b.atomic(path,dict(stamp="expected",payload=payload,sha256=b.checksum(payload)))
            self.assertEqual(b.reusable(path,"expected"),payload)
            with self.assertRaisesRegex(ValueError,"contract"):
                b.reusable(path,"changed")
            altered=b.read(path)
            altered["payload"]["latency"][0]=2
            b.atomic(path,altered)
            with self.assertRaisesRegex(ValueError,"payload"):
                b.reusable(path,"expected")

    def test_cpu_statistics_and_report(self):
        cases=list(b.schedule())
        payloads=[]
        for case in cases:
            index=b.MODELS.index(case["model"])
            ms=1+index*case["seed"]/100+case["batch"]
            payloads.append(dict(latency=[ms+i/10000 for i in range(b.TIMED)],parameters=100+index,
                                 trainable_parameters=100+index,peak_allocated_bytes=1500,peak_reserved_bytes=2000))
        metrics={(m,s):dict.fromkeys(b.METRICS,.9) for m in b.MODELS for s in b.SEEDS}
        measured=[b.measure(c,p) for c,p in zip(cases,payloads,strict=True)]
        self.assertAlmostEqual(measured[1]["mean_batch_ms"]/2,measured[1]["ms_per_image"])
        summary,paired=b.analysis(measured)
        self.assertEqual(len(summary),30)
        self.assertEqual(len(paired),6)
        first=paired[0]
        expected=stats.ttest_rel([r["mean_batch_ms"] for r in measured if r["model"]=="early_fusion" and r["batch"]==1],
                                 [r["mean_batch_ms"] for r in measured if r["model"]=="rgb" and r["batch"]==1])
        self.assertAlmostEqual(first["t"],expected.statistic)
        self.assertAlmostEqual(first["p_raw"],expected.pvalue)
        self.assertAlmostEqual(first["t"],first["dz"]*10**.5)
        with self.assertRaises(ValueError):
            b.analysis(measured[:-1])
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            b.publish(out,cases,payloads,metrics,"fixture")
            b.publish(out,cases,payloads,metrics,"fixture")
            self.assertEqual(len(b.rows(out/"latency_samples.csv")),12000)
            self.assertEqual(len(b.rows(out/"performance_vs_cost.csv")),60)
            self.assertEqual(len(list((out/"figures").glob("*.png"))),8)


if __name__=="__main__":
    unittest.main()
