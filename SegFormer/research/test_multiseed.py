"""Synthetic Phase 8-B coverage. No project dataset or real Holdout is opened."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats
import torch
from torch.utils.data import DataLoader

import multiseed as m
import multiseed_statistics as s
from hyperparameter_search import atomic, read, sha
from multiseed_holdout import authorize, fixed_evaluate
from train_rgb_loss import OrderAudit, seed_training


def synthetic(root,render=True):
    target=root/"synthetic"
    target.mkdir()
    atomic(target/"statistical_plan.json",s.PLAN)
    plan=dict(code=m.source_identity(),evaluator=m.versions()["source_sha256"],
              protocol_sha256=sha(m.ROOT/"common_evaluator/protocol.json"),validation_hashes={})
    atomic(target/"experiment_config.json",plan)
    runs=[]
    fake_test=[]
    for trial in m.matrix():
        model,seed=trial["model"],trial["seed"]
        folder=target/trial["folder"]
        ck=folder/"checkpoint"
        ck.mkdir(parents=True)
        for filename in ("model.safetensors","config.json","input_spec.json"):
            (ck/filename).write_text("synthetic",encoding="utf-8")
        ev=folder/"val"
        ev.mkdir()
        scores=.7+.02*s.MODELS.index(model)+.002*(seed-43)*(s.MODELS.index(model)+1)
        metrics={k:scores for k in s.METRICS}
        metrics.update(pixel_fpr=.01,detected_regions=20,missed_regions=3,tp=40,fp=2,fn=5,tn=100)
        atomic(ev/"evaluation_summary.json",dict(metrics,selected_threshold=.25))
        atomic(ev/"evaluation_manifest.json",{})
        (ev/"per_region_metrics.csv").write_text("id\nfixture\n",encoding="utf-8")
        (ev/"threshold_curve.csv").write_text("pixel_fpr,region_recall\n0,0\n0.02,.75\n",encoding="utf-8")
        (folder/"epochs.csv").write_text("train_loss,val_loss,train_seconds,train_peak_allocated_bytes\n0.4,0.5,1,42\n",encoding="utf-8")
        atomic(folder/"status.json",dict(state="validation_completed",attempt=1))
        good=dict(model=model,seed=seed,result_path=ev.relative_to(target).as_posix(),**metrics)
        runs.append(dict(**trial,checkpoint=ck.relative_to(target).as_posix(),weights_sha256=sha(ck/"model.safetensors"),
            checkpoint_config_sha256=sha(ck/"config.json"),input_spec_sha256=sha(ck/"input_spec.json"),
            threshold=.25,validation=good,validation_summary_sha256=sha(ev/"evaluation_summary.json"),
            validation_manifest_sha256=sha(ev/"evaluation_manifest.json"),
            validation_regions_sha256=sha(ev/"per_region_metrics.csv"),epochs_sha256=sha(folder/"epochs.csv"),
            epochs_csv=(folder/"epochs.csv").relative_to(target).as_posix(),train_order=["fixture"]*20))
        out=folder/"synthetic_holdout.json"
        atomic(out,dict(curve=[dict(pixel_fpr=0,region_recall=0),dict(pixel_fpr=.02,region_recall=.8)]))
        fake_test.append(dict(good,result_path=out.relative_to(target).as_posix()))
    seal,frozen=m.freeze(SimpleNamespace(root=target),plan,dict(split_sha256="fixture"),runs)
    validation={"validation":[r["validation"] for r in runs]}
    if render:
        m.publish(target,"validation_analysis",validation,frozen)
    try:
        authorize(target,seal,False)
    except PermissionError:
        pass
    else:
        raise AssertionError("Holdout gate was bypassed")
    authorize(target,seal,True)
    m.freeze(SimpleNamespace(root=target),plan,dict(split_sha256="fixture"),runs)
    if render:
        m.publish(target,"statistical_analysis",dict(validation,test=fake_test),frozen)
        m.publish(target,"statistical_analysis",dict(validation,test=fake_test),frozen)
    return target,seal,frozen


class MultiseedTests(unittest.TestCase):
    def test_matrix_and_rng(self):
        import random
        from hyperparameter_search import command
        matrix=list(m.matrix())
        self.assertEqual(len(matrix),30)
        self.assertEqual(sum(r["epochs"] for r in matrix),700)
        self.assertEqual([r["seed"] for r in matrix[::3]],list(range(43,53)))
        self.assertEqual({r["model"]:(r["lr"],r["gamma"],r["epochs"]) for r in matrix},
                         {"rgb":("1e-4",2,20),"early_fusion":("1e-4",2,20),"sssa":("1e-4",1,30)})
        args=SimpleNamespace(**{k:Path("unused") for k in ("references","split","npz_dir","masks","val_masks")})
        cli=command(args,matrix[0],"train",Path("unused"))
        self.assertEqual(cli[cli.index("--multiseed-seed")+1],"43")
        class Samples(list):
            names=[str(i) for i in range(20)]
        def order(seed):
            seed_training(seed)
            rng=(random.random(),np.random.uniform(),float(torch.rand(())))
            ds=OrderAudit(Samples(range(20)))
            list(DataLoader(ds,batch_size=2,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed)))
            return rng,ds.epoch_digest()
        self.assertEqual(order(43),order(43))
        self.assertNotEqual(order(43),order(44))

    def test_paired_cross_check(self):
        a=np.linspace(.5,.8,10)
        b=a-np.linspace(-.01,.1,10)**2
        result,diffs=s.paired(a,b)
        ref=stats.ttest_rel(a,b)
        ci=ref.confidence_interval()
        self.assertAlmostEqual(result["t"],ref.statistic)
        self.assertAlmostEqual(result["p_raw"],ref.pvalue)
        self.assertAlmostEqual(result["ci_low"],ci.low)
        self.assertAlmostEqual(result["ci_high"],ci.high)
        self.assertAlmostEqual(result["t"],result["dz"]*np.sqrt(10))
        self.assertEqual(s.holm([.03,.01,.04]),[.06,.03,.06])
        self.assertEqual(s.holm([None,.01,.03]),[None,.03,.06])
        self.assertEqual(s.paired(np.zeros(10),np.zeros(10))[0]["permutation_p"],1)
        self.assertEqual(s.paired(np.ones(10),np.zeros(10))[0]["permutation_p"],2/1024)
        self.assertIsNone(s.paired(a,a)[0]["dz"])

    def test_missing_or_duplicate_seed(self):
        good=[dict(model=r["model"],seed=r["seed"]) for r in m.matrix()]
        for bad in (good[:-1],good[:-1]+[good[0]]):
            with self.assertRaises(ValueError):
                s.checked(bad)

    def test_freeze_detects_modified_threshold(self):
        with TemporaryDirectory() as tmp:
            root,seal,frozen=synthetic(Path(tmp),render=False)
            row=frozen["runs"][0]
            path=root/row["validation"]["result_path"]/"evaluation_summary.json"
            atomic(path,dict(read(path),selected_threshold=.2))
            with self.assertRaisesRegex(ValueError,"threshold"):
                authorize(root,seal,True)
            atomic(root/"frozen_manifest.json",dict(frozen,representative="altered"))
            with self.assertRaisesRegex(ValueError,"Manifest changed"):
                authorize(root,seal,True)

    def test_fixed_holdout_reports_fpr_over_cap_and_its_own_denominator(self):
        pixels={"g_fixture":np.array([0,1]),"r_0":np.array([0,1])}
        bundle={"images":[dict(id=1,filename="fixture",group="A")],
                "regions":[dict(id="fixture:p001",filename="fixture",area=2,key="r_0",label="glass")]}
        with TemporaryDirectory() as tmp:
            maps=Path(tmp)
            np.save(maps/"fixture.npy",np.full((512,768),.6,dtype=np.float32))
            val=fixed_evaluate(maps,bundle,pixels,.5)
            self.assertEqual(val["metrics"]["pixel_fpr"],1)
            self.assertEqual(val["metrics"]["detected_regions"],1)
            self.assertEqual(len(val["regions"]),1)


if __name__=="__main__":
    unittest.main()
