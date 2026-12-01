import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from scripts.tkg_release import repair_layout, enrich_affiliation
from tkg_publications import affiliation_state, displayable_affiliations, resolve_snapshot


class ReleaseTests(unittest.TestCase):
    def test_runtime_paths_from_blank_example_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            backend = root / "backend"
            backend.mkdir()
            source = Path(__file__).parent
            for name in ("data_loader.py", "tkg_publications.py"):
                shutil.copyfile(source / name, backend / name)

            def paths(cache, data):
                env = dict(os.environ, CACHE_DIR=cache, LOCAL_DATA_DIR=data)
                output = subprocess.check_output(
                    [sys.executable, "-c", "import data_loader as d,json,tkg_publications as t; "
                     "assert d.LOCAL_DATA_DIR == t.configured_snapshot(); "
                     "print(json.dumps([d.CACHE_DIR,d.LOCAL_DATA_DIR]))"],
                    cwd=backend, env=env, text=True,
                )
                return list(map(Path, json.loads(output)))

            self.assertEqual(paths("", ""), [root / "tmp" / "matrix_cache", root / "data"])
            self.assertTrue((root / "tmp" / "matrix_cache").is_dir())

            custom_cache = root / "custom cache"
            bundle = root / "bundle"
            version = bundle / "release-v1"
            version.mkdir(parents=True)
            (version / "snapshot_manifest.json").write_text('{"snapshot_version":"v1"}')
            (bundle / "active-snapshot.json").write_text('{"path":"release-v1","snapshot_version":"v1"}')
            self.assertEqual(paths(str(custom_cache), str(bundle)), [custom_cache, version])
            self.assertTrue(custom_cache.is_dir())

    def test_neighbor_rows_follow_identity_through_merge(self):
        source = {'ids': [10, 30, 40], 'neighbors': {'neighbors': {'0': [1, 2, 3], '1': [0, 1], '2': [1, 2]}}}
        result = repair_layout(copy.deepcopy(source), [10, 20, 30, 40], {20: 30})
        self.assertEqual(result['neighbors']['neighbors'], {'0': [1, 2], '1': [0], '2': [1]})
        self.assertEqual(source['neighbors']['neighbors']['0'], [1, 2, 3])

    def test_wrong_index_space_fails_closed(self):
        with self.assertRaises(ValueError):
            repair_layout({'ids': [30, 10], 'neighbors': {}}, [10, 30], {})

    def test_job_titles_follow_the_recorded_period(self):
        history=[{'start_year':2000,'end_year':2005,'role_title':'Assistant professor','ror_id':'ror'},
                 {'start_year':2006,'end_year':None,'role_title':'Professor','ror_id':'ror'}]
        row={'institution':'Institute','start_year':2000,'end_year':2005}
        enrich_affiliation(row,history)
        self.assertEqual(row['role_title'],'Assistant professor')
        unknown={'institution':'Institute','start_year':1990,'end_year':1995}
        enrich_affiliation(unknown,history)
        self.assertNotIn('role_title',unknown)

    def test_affiliation_states_and_no_single_token_guess(self):
        history = [{'institution': 'Harvard University', 'verification': 'verified_orcid'},
                   {'institution': 'University of Alabama at Birmingham', 'verification': 'inferred'}]
        self.assertEqual(affiliation_state('Harvard University', '', history), 'confirmed')
        self.assertEqual(affiliation_state('University of Alabama at Birmingham', '', history), 'in_history')
        self.assertEqual(affiliation_state('Harvard Medical School', '', history), 'unrecognised')
        self.assertEqual(affiliation_state('', '', history), 'unknown')

    def test_pointer_requires_matching_version(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'release').mkdir()
            (base / 'active-snapshot.json').write_text(json.dumps({'path': 'release', 'snapshot_version': 'v1'}))
            (base / 'release/snapshot_manifest.json').write_text(json.dumps({'snapshot_version': 'v2'}))
            with self.assertRaises(RuntimeError):
                resolve_snapshot(directory)
            (base / 'release/snapshot_manifest.json').write_text(json.dumps({'snapshot_version': 'v1'}))
            self.assertEqual(resolve_snapshot(directory), str((base / 'release').resolve()))

    def test_display_filter_and_tolerant_numbers(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
        from build_tkg_snapshot import to_int
        row={'affiliations':[{'institution':'A','source':'orcid'},{'institution':'B','source':'openalex_low_conf'},{'institution':' '}]}
        self.assertEqual([a['institution'] for a in displayable_affiliations(row)],['A'])
        self.assertEqual([to_int(v) for v in ('2020','2020.0','',None,' 7 ')],[2020,2020,None,None,7])

    def test_pending_edits_are_retained_for_review_but_not_displayed(self):
        row={'affiliations':[{'institution':'ORCID Institute','source':'orcid','is_current':True}]}
        reviews=[{'group_id':'orcid institute','state':'pending','override':{'institution':'Edited Institute'}},
                 {'group_id':'addition','state':'pending','override':{'institution':'Added Institute'}}]
        self.assertEqual([a['institution'] for a in displayable_affiliations(row,reviews)],['ORCID Institute'])
        reviews[1]['state']='approved'
        self.assertEqual([a['institution'] for a in displayable_affiliations(row,reviews)],['ORCID Institute','Added Institute'])

    def test_edited_roles_preserve_distinct_periods(self):
        row={'affiliations':[{'institution':'Institute','source':'orcid','role_title':'Old title'},
                             {'institution':'Institute','source':'orcid','role_title':'Another old title'}]}
        records=[{'role_title':'Assistant Professor','start_year':2010,'end_year':2018,'is_current':False},
                 {'role_title':'Professor','start_year':2018,'end_year':None,'is_current':True}]
        review={'group_id':'institute','state':'approved','override':{'institution':'Institute','records':records}}
        displayed=displayable_affiliations(row,[review])
        self.assertEqual([{key:a[key] for key in records[0]} for a in displayed],records)
        self.assertTrue(all(a['trusted'] and a['source']=='owner_approved' and 'records' not in a for a in displayed))
        self.assertEqual(len(displayable_affiliations({'affiliations':[]},[review])),2)
        self.assertEqual(row['affiliations'][0]['role_title'],'Old title')

    def test_refresh_uses_the_display_filter(self):
        import inspect
        from scripts import tkg_release
        self.assertIn('displayable_affiliations(row)',inspect.getsource(tkg_release.refresh_release))


if __name__ == '__main__':
    unittest.main()
