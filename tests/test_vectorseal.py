import unittest
from dataclasses import replace
from vectorseal import (MODEL_A, MODEL_B, RECORDS, benchmark, check_compatibility,
                        manifest, fixture_vectors, ranking_metrics)

class FingerprintTests(unittest.TestCase):
    def test_same_model_and_corpus_compatible(self):
        self.assertTrue(check_compatibility(manifest(MODEL_A,RECORDS),manifest(MODEL_A,RECORDS))['compatible'])
    def test_same_dimension_different_model_is_blocked(self):
        a,b=manifest(MODEL_A,RECORDS),manifest(MODEL_B,RECORDS)
        self.assertEqual(a.dimension,b.dimension)
        result=check_compatibility(a,b)
        self.assertFalse(result['compatible'])
        self.assertIn('model',[m['field'] for m in result['mismatches']])
        self.assertIn('revision',[m['field'] for m in result['mismatches']])
    def test_incomplete_manifests_are_not_compatible(self):
        result=check_compatibility({}, {})
        self.assertFalse(result['compatible'])
        self.assertEqual(len(result['mismatches']),7)
    def test_each_manifest_field_is_checked(self):
        a=manifest(MODEL_A,RECORDS)
        for field in ('revision','pooling','normalization','metric','corpus_sha256','dimension'):
            b=replace(a,**{field:'different'})
            self.assertIn(field,[x['field'] for x in check_compatibility(a,b)['mismatches']])

class RetrievalTests(unittest.TestCase):
    def test_corpus_has_labeled_relevance_and_48_items(self):
        self.assertEqual(len(RECORDS),48)
        self.assertTrue(all(r['labels'] and r['relevant_ids'] for r in RECORDS))
    def test_fixture_is_repeatable_and_has_three_comparisons(self):
        a=benchmark('fixture'); b=benchmark('fixture')
        self.assertEqual(a,b)
        self.assertEqual(set(a['conditions']),{'A/A','B/B','A/B'})
        for metric in a['conditions'].values():
            self.assertEqual(metric['queries'],48)
            self.assertTrue(0<=metric['recall_at_1']<=metric['recall_at_3']<=1)
            self.assertTrue(0<=metric['mrr']<=1)
        self.assertIn('not neural',a['source'])

if __name__=='__main__': unittest.main()
