import hashlib
from pathlib import Path
import tempfile
import unittest

from development.verify_inputs import verify


class InputVerification(unittest.TestCase):
    def test_relocated_inputs_and_original_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkout"
            data = Path(tmp) / "external"
            root.mkdir()
            data.mkdir()
            sidecar = root / "flight.json"
            cache = data / "flight.npz"
            archive = data / "flight.zip"
            for f in (sidecar, cache, archive):
                f.write_bytes(f.name.encode())
            (root / cache.name).symlink_to(cache)
            def sha(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            entry = dict(sequence="flight", metadata=sidecar.name, metadata_sha256=sha(sidecar),
                         local_cache_candidate=cache.name, recorded_cache_sha256=sha(cache),
                         recorded_archive_sha256=sha(archive))
            self.assertEqual(verify(root, [entry], data), [])
            cache.write_bytes(b"wrong")
            archive.unlink()
            errors = verify(root, [entry], data)
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("SHA-256" in error and cache.name in error for error in errors))
            self.assertTrue(any(archive.name in error for error in errors))

    def test_missing_inputs_report_each_flight(self):
        with tempfile.TemporaryDirectory() as tmp:
            entries = [dict(sequence=s, metadata=s+".json", metadata_sha256="0"*64,
                            local_cache_candidate=s+".npz", recorded_cache_sha256="0"*64)
                       for s in ("first", "second")]
            errors = verify(Path(tmp), entries)
            self.assertEqual(len(errors), 4)
            self.assertEqual({error.split(":")[0] for error in errors}, {"first", "second"})
