import json
from pathlib import Path
import tempfile
import unittest

import torch

from llm_alignment import __version__
from llm_alignment.lora import fingerprint
from llm_alignment.model import Decoder,ModelConfig
from llm_alignment.pipeline import run,verify_manifest
from llm_alignment.profiling import profile


class ReleaseTests(unittest.TestCase):
    def test_profile_equivalence_and_source_integrity(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model=Decoder(ModelConfig(width=16,layers=1))
        before=fingerprint(model)
        result=profile(model,repeats=2,warmup=0,batch=3,max_new=4)
        self.assertTrue(result["checks"]["identical_actions"])
        self.assertEqual(fingerprint(model),before)
        self.assertGreater(result["median_speedup"],0)
        self.assertEqual(len(result["batched"]["samples_ms"]),2)
        self.assertTrue(result["training_profile_top_self_cpu"])

    def test_pipeline_manifest_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run"
            manifest=run(root,preset="smoke")
            self.assertEqual(manifest["package_version"],__version__)
            self.assertEqual(len(manifest["stages"]),8)
            self.assertEqual(len(manifest["artifacts"]),17)
            self.assertEqual(manifest,verify_manifest(root))
            self.assertTrue((root/"sft/lora-adapter.pt").is_file())
            with self.assertRaises(ValueError):
                run(root)
            artifact=root/"evaluation.json"
            artifact.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"integrity"):
                verify_manifest(root)

    def test_manifest_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run"; root.mkdir()
            (Path(d)/"outside").write_text("x")
            (root/"manifest.json").write_text(json.dumps({"schema_version":1,"status":"complete",
                "artifacts":[{"path":"../outside","bytes":1,"sha256":"bad"}]}))
            with self.assertRaisesRegex(ValueError,"invalid artifact"):
                verify_manifest(root)


if __name__=="__main__":
    unittest.main()
