"""Local tests for the search grid, restart policy and ranking."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hyperparameter_search as h
from evaluate_hyperparameter_search import ranking


class SearchTests(unittest.TestCase):
    def test_grid(self):
        trials=list(h.grid())
        self.assertEqual(len(trials),27)
        self.assertEqual(len({r["folder"] for r in trials}),27)
        self.assertEqual([r["model"] for r in trials],[m for m in h.MODELS for _ in range(9)])
        self.assertTrue(all((r["lr"],r["gamma"])==("6e-5",2) for r in trials if r["trial"]=="H05"))
        self.assertEqual(len(trials)*len(h.EPOCHS)*84,6804)

    def test_ranking(self):
        a=dict(small_detected=34,detected=231,auspro=.93,epoch=20,lr="6e-5",gamma=2,trial="H05")
        self.assertLess(ranking(a),ranking(dict(a,small_detected=33,detected=240)))
        self.assertLess(ranking(dict(a,epoch=10,lr="1e-4")),ranking(a))
        self.assertLess(ranking(a),ranking(dict(a,lr="1e-4")))
        self.assertLess(ranking(a),ranking(dict(a,gamma=3)))

    def test_lock_blocks_another_process(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"shared.lock"
            code="from pathlib import Path; from hyperparameter_search import lock\nwith lock(Path(__import__('sys').argv[1])): pass"
            cmd=[sys.executable,"-B","-c",code,str(path)]
            folder=Path(h.__file__).parent
            with h.lock(path):
                self.assertNotEqual(subprocess.run(cmd,cwd=folder,capture_output=True).returncode,0)
            self.assertEqual(subprocess.run(cmd,cwd=folder,capture_output=True).returncode,0)

    def test_restart_retains_failed_attempt_and_skips_verified_work(self):
        trial=next(h.grid())
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/trial["folder"]
            failed=folder/"attempt_001"
            failed.mkdir(parents=True)
            (failed/"partial.txt").write_text("retained")
            args=SimpleNamespace(root=root)
            jobs=[]
            def train_validation(attempt,*_):
                if not (attempt/"valid").exists():
                    raise ValueError("interrupted")
            def export_validation(output,*_):
                if not (output/"valid").exists():
                    raise ValueError("incomplete")
                return {"test":True}
            def work(args,trial,kind,out,log,ck=None):
                jobs.append((kind,out))
                out.mkdir()
                if kind=="export" and "epoch_020" in str(out) and "export_001" in str(out):
                    raise RuntimeError("simulated export crash")
                (out/"valid").touch()
            with patch.object(h,"verify_training",train_validation),patch.object(h,"verify_export",export_validation),patch.object(h,"worker",work):
                with self.assertRaisesRegex(RuntimeError,"crash"):
                    h.run_trial(args,trial,{},[],"",dict(state="failed",attempt=1))
                s=h.state_for(folder)
                self.assertEqual(s["attempt"],2)
                self.assertEqual(s["state"],"exporting")
                s=h.run_trial(args,trial,{},[],"",s)
                self.assertEqual(s["state"],"completed")
                self.assertEqual(s["exports"]["20"]["version"],2)
                self.assertEqual([kind for kind,_ in jobs].count("train"),1)
                self.assertEqual([kind for kind,out in jobs if "epoch_010" in str(out)],["export"])
                first=len(jobs)
                h.run_trial(args,trial,{},[],"",s)
                self.assertEqual(len(jobs),first)
                self.assertEqual((failed/"partial.txt").read_text(),"retained")

    def test_shared_loop_records_search_lr_and_selected_checkpoints(self):
        import torch
        import train_rgb_loss as shared

        class Model(torch.nn.Linear):
            config=SimpleNamespace(num_channels=3,label2id={"fg":1})

            @classmethod
            def from_pretrained(cls,*args,**kwargs):
                return cls(3,2),{}

            def save_pretrained(self,path,**kwargs):
                path.mkdir(parents=True)
                (path/"model.safetensors").write_bytes(b"fixture")

        with TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            split=Path(tmp)/"split.csv"
            split.write_text("split\n")
            args=SimpleNamespace(out=out,split=split,initial_state=Path(tmp),experiment="fixture",
                search_trial="H09",search_lr=1e-4,search_checkpoints=(10,20,30),epochs=30,gamma=3,
                loss="focal-dice",alpha_fp=.3,beta_fn=.7,smoothing=.5,weight_maps=None)
            class Samples(list):
                num_channels=3
            def epoch(model,loader,opts,alignment,device,optimizer=None,scaler=None):
                self.assertEqual(opts.gamma,3)
                if optimizer:
                    self.assertEqual(optimizer.param_groups[0]["lr"],1e-4)
                    self.assertFalse(optimizer.state)
                return (1.,.4,.6)
            with (patch.object(shared,"run_epoch",epoch),
                  patch.object(torch.cuda,"synchronize"),
                  patch.object(torch.cuda,"get_device_name",return_value="fixture"),
                  patch.object(torch.amp,"GradScaler",return_value=object()),
                  patch.object(shared,"git_state",return_value={})):
                shared.log_training(args,{},torch.device("cpu"),Samples([1]),Samples([1]),
                    {},{},{"fg":1},"split","val",{},None,lambda cfg:None,Model,"fixture")
            log=h.rows(out/"epochs.csv")
            self.assertEqual(len(log),30)
            self.assertEqual([int(r["epoch"]) for r in log if r["checkpoint"]],[10,20,30])
            self.assertTrue(all(float(r["learning_rate"])==1e-4 for r in log))


if __name__=="__main__":
    unittest.main()
