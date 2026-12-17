import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from path_config import Held, PathTemplate, Unmatched


HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "example_1_config.txt"
BOLD = "ep2d_bold_2mm_p2s2_TR2_resting"
DWI = "ep2d_diff_mddw_p2_s2_iso_2mm_AP_b700"
SCOUT = "AAhead_scout"
GRE = "gre_field_mapping_1"
ASL = "asl_2d_tra_AP_4mm"
ANAT = "sag_t1_mprage_p3_iso_munich"
PE = {"PhaseEncodingDirection": "j-"}


class TemplateTests(unittest.TestCase):
    def test_optional_and_repeated_fields(self):
        template = PathTemplate(
            "{subject}_{session}_{date}/{subject}_{session}_{date}_{scan}_{timestamp}_{series}_{variant}"
        )
        for visit, session in (("P01_POST_20260316", "POST"), ("P01_SE01_20260316", "SE01"),
                               ("P01_20260316", None)):
            with self.subTest(visit=visit):
                parsed = template.match((visit, f"{visit}_gre_field_mapping_1_20260316135751_15_e2_ph"))
                self.assertEqual(parsed.get("session"), session)
                self.assertEqual(parsed["series"], "15")
                self.assertEqual(parsed["variant"], "e2_ph")
        with self.assertRaises(Unmatched):
            template.match(("P01_20260316", "P02_20260316_T1_20260316135751_1"))
        with self.assertRaises(Unmatched):
            template.match(("P01_20260316", "P01_POST_20260316_T1_20260316135751_1"))
        with self.assertRaises(Held):
            PathTemplate("{subject}_{scan}_{variant}").match(("P01_T1_extra",))


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.source = self.root / "input"
        self.source.mkdir()
        self.output = self.source / "bids"
        self.visit = "P01_POST_20260316"
        self.target = self.output / "sub-P01" / "ses-post"

    def nifti(self, sequence, series, meta=None, *, visit=None, variant="", volumes=None, compressed=False):
        visit = visit or self.visit
        folder = self.source / visit
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / f"{visit}_{sequence}_20260316135751_{series}{variant}"
        image = nib.Nifti1Image(np.zeros((2, 2, 2) + ((volumes,) if volumes else ()), dtype=np.int16), np.eye(4))
        nib.save(image, stem.with_suffix(".nii.gz" if compressed else ".nii"))
        if meta is not None:
            stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        return stem

    def cli(self, *options, config=EXAMPLE, code=0):
        result = subprocess.run([sys.executable, str(HERE / "source_to_bids.py"), str(self.source),
                                 "--config", str(config), "--output", str(self.output), *options],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def test_example_outputs_and_retry(self):
        self.nifti(BOLD, 9, {**PE, "RepetitionTime": 2}, volumes=2)
        self.nifti("ep2d_bold_2mm_p2s2_tr2_ref_pa", 13,
                   {"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05})
        gradients = self.nifti(DWI, 33, PE, volumes=2, compressed=True)
        gradients.with_suffix(".bval").write_text("0 700\n")
        gradients.with_suffix(".bvec").write_text("0 1\n0 0\n0 0\n")
        self.nifti(DWI, 36, PE)
        self.nifti(ANAT, 5, {"ImageType": ["ORIGINAL"], "SeriesDescription": ANAT})
        self.nifti(ANAT, 10, {"ImageType": ["DERIVED"]})
        self.nifti(GRE, 14, {"EchoTime": 0.006}, variant="_e1")
        self.nifti(GRE, 14, {"EchoTime": 0.008}, variant="_e2")
        self.nifti(GRE, 15, {"EchoTime1": 0.006, "EchoTime2": 0.008}, variant="_e2_ph")
        self.nifti(ASL, 54, PE, volumes=2)
        for sequence, index in ((SCOUT, 1), ("cor_vessel_scout_head", 22), ("sagittal_vessel_scout_head", 28)):
            self.nifti(sequence, index, {})
        physio = self.source / self.visit / "Physio" / "nested"
        physio.mkdir(parents=True)
        (physio / "ecg.txt").write_text("vendor recording")
        preview = self.cli("--dry-run")
        self.assertFalse(self.output.exists())
        self.assertIn("missing gradient pair", preview)
        self.assertIn("source ASL context sidecar is missing", preview)
        self.cli()
        self.assertTrue((self.target / "func/sub-P01_ses-post_task-rest_dir-AP_run-9_bold.nii.gz").is_file())
        self.assertTrue((self.target / "fmap/sub-P01_ses-post_phasediff.nii.gz").is_file())
        self.assertTrue((self.target / "anat/sub-P01_ses-post_run-5_T1w.nii.gz").is_file())
        self.assertTrue((self.target / "anat/sub-P01_ses-post_run-10_T1w.nii.gz").exists())
        self.assertTrue((self.target / "perf/sub-P01_ses-post_dir-AP_run-54_asl.nii.gz").exists())
        bvec = self.target / "dwi/sub-P01_ses-post_acq-b700_dir-AP_run-33_dwi.bvec"
        self.assertEqual(bvec.read_bytes(), gradients.with_suffix(".bvec").read_bytes())
        sourcedata = self.output / "sourcedata/sub-P01/ses-post"
        self.assertEqual(len(list((sourcedata / "scout").glob("*.nii.gz"))), 3)
        self.assertEqual((sourcedata / "physio/nested/ecg.txt").read_text(), "vendor recording")
        self.assertIn("skipped:", self.cli())
        self.assertFalse(list(self.output.glob(".bundle-*")))

    def test_example_discovers_visit_files_and_only_explicit_copy_tree(self):
        self.nifti(SCOUT, 1, {})
        visit = self.source / self.visit
        series = visit / "01_numbered_series"
        series.mkdir()
        (series / "extra.nii").write_text("must never be inspected")
        nested_physio = series / "Physio"
        nested_physio.mkdir()
        (nested_physio / "unexpected.ecg").write_text("excluded")
        physio = visit / "Physio"
        physio.mkdir()
        (physio / "recording.ecg").write_text("selected")
        report = self.cli("--dry-run")
        self.assertNotIn("01_numbered_series", report)
        self.cli()
        copied = self.output / "sourcedata/sub-P01/ses-post/physio"
        self.assertEqual(sorted(path.name for path in copied.iterdir()), ["recording.ecg"])

    def test_mapped_anatomy_uses_series_to_distinguish_exports(self):
        self.nifti(ANAT, 5)
        self.nifti(ANAT, 7, {"SeriesDescription": "MPR acquisition"})
        self.nifti(ANAT, 10, {"ImageType": ["DERIVED"]})
        self.cli()
        self.assertEqual(
            sorted(path.name for path in (self.target / "anat").glob("*.nii.gz")),
            ["sub-P01_ses-post_run-10_T1w.nii.gz", "sub-P01_ses-post_run-5_T1w.nii.gz",
             "sub-P01_ses-post_run-7_T1w.nii.gz"],
        )

    def test_changed_source_requires_explicit_overwrite(self):
        scout = self.nifti(SCOUT, 1, {"SeriesDescription": "scout"})
        self.cli()
        scout.with_suffix(".json").write_text('{"SeriesDescription":"updated"}')
        self.assertIn("source changed", self.cli("--dry-run", code=1))
        self.cli("--overwrite")
        path = self.output / "sourcedata/sub-P01/ses-post/scout/sub-P01_ses-post_acq-head_run-1_scout.json"
        self.assertEqual(json.loads(path.read_text())["SeriesDescription"], "updated")
        path.unlink()
        self.assertIn("incomplete", self.cli("--overwrite", code=1))

    def test_preserves_json_and_optional_sidecars_unchanged(self):
        asl = self.nifti(ASL, 54, volumes=2)
        context = asl.with_name(asl.name + "_aslcontext.tsv")
        context.write_bytes(b"volume_type\r\ncontrol\r\n")
        m0 = self.nifti(ASL + "_m0_calib", 57)
        original = b'{ "IntendedFor": "unresolved.nii", "Vendor": "preserve me" }\n'
        m0.with_suffix(".json").write_bytes(original)
        bold = self.nifti(BOLD, 9, volumes=2)
        bold.with_suffix(".json").write_bytes(b"{bad json")
        report = self.cli("--dry-run")
        self.assertIn("source JSON sidecar is missing", report)
        self.assertIn("source JSON could not be interpreted", report)
        self.cli()
        perf = self.target / "perf"
        self.assertEqual((perf / "sub-P01_ses-post_dir-AP_run-54_aslcontext.tsv").read_bytes(),
                         context.read_bytes())
        self.assertFalse((perf / "sub-P01_ses-post_dir-AP_run-54_asl.json").exists())
        self.assertEqual((perf / "sub-P01_ses-post_dir-AP_run-57_m0scan.json").read_bytes(), original)
        self.assertEqual((self.target / "func/sub-P01_ses-post_task-rest_dir-AP_run-9_bold.json").read_bytes(),
                         b"{bad json")
        with (self.output / "conversion_manifest.tsv").open() as manifest:
            warnings = [row["warnings"] for row in csv.DictReader(manifest, delimiter="\t")]
        self.assertTrue(any("PhaseEncodingDirection" in value for value in warnings))

    def test_held_inputs_do_not_block_a_valid_scan(self):
        self.nifti(SCOUT, 1, {})
        self.nifti(GRE, 14, {"EchoTime": 0.006}, variant="_e1")
        bad = self.nifti(BOLD, 9, {})
        bad.with_suffix(".nii").write_text("invalid image")
        self.cli()
        with (self.output / "conversion_manifest.tsv").open() as manifest:
            rows = list(csv.DictReader(manifest, delimiter="\t"))
        self.assertEqual(sorted(row["status"] for row in rows), ["converted", "converted", "held"])
        self.assertTrue((self.target / "fmap/sub-P01_ses-post_magnitude1.nii.gz").exists())
        self.assertTrue(any("could not read" in row["reason"] for row in rows))

    def test_destination_and_visit_collisions_block_writes(self):
        self.nifti(SCOUT, 1, {})
        self.nifti(SCOUT, "001", {}, compressed=True)
        self.assertIn("destination collision", self.cli(code=1))
        self.assertFalse(self.output.exists())
        self.nifti(SCOUT, 5, {}, visit="P02_20260316")
        self.nifti(SCOUT, 8, {}, visit="P02_SE01_20260320")
        self.assertIn("visit collision", self.cli("--dry-run", code=1))
        self.assertFalse(self.output.exists())

    def test_raw_dwi_holds_bad_gradients_and_preserves_other_sidecars(self):
        dwi = self.nifti(DWI, 33, volumes=2)
        dwi.with_suffix(".bval").write_text("0 700\n")
        dwi.with_suffix(".bvec").write_text("0 0\n0 0\n0 0\n")
        epi = self.nifti("ep2d_bold_2mm_p2s2_tr2_ref_pa", 13)
        epi.with_suffix(".bval").write_text("0\n")
        report = self.cli("--dry-run")
        self.assertIn("invalid gradient vector norms", report)
        self.cli()
        self.assertFalse((self.target / "dwi").exists())
        self.assertEqual((self.target / "fmap/sub-P01_ses-post_acq-rest_dir-PA_run-13_epi.bval").read_text(),
                         "0\n")

    def test_orphan_destination_sidecar_blocks_conversion(self):
        self.nifti(ANAT, 5)
        anat = self.target / "anat"
        anat.mkdir(parents=True)
        orphan = anat / "sub-P01_ses-post_run-5_T1w.json"
        orphan.write_text('{"unrelated": true}')
        self.assertIn("existing sidecar has no mapped source", self.cli(code=1))
        self.assertFalse(orphan.with_suffix(".nii.gz").exists())
        self.assertEqual(orphan.read_text(), '{"unrelated": true}')

    def test_generic_nested_and_sessionless_config(self):
        config = self.root / "generic.ini"
        config.write_text("[dataset]\nname=Generic\nsource_extension=.nii\n"
                          "path_template=patients/{subject}/{location}/{scan}_{run}\n"
                          "[scans]\nt1=customFolder/customSuffix, run={run}, custom=one\n")
        for folder, filename in (("cube", "t1_1"), ("second", "t1_2")):
            path = self.source / "patients" / "Subject01" / folder
            path.mkdir(parents=True)
            nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.int16), np.eye(4)), path / (filename + ".nii"))
        self.cli(config=config)
        self.assertTrue((self.output / "sub-Subject01/customFolder/sub-Subject01_run-1_custom-one_customSuffix.nii.gz").exists())
        self.assertTrue((self.output / "sub-Subject01/customFolder/sub-Subject01_run-2_custom-one_customSuffix.nii.gz").exists())


if __name__ == "__main__":
    unittest.main()
