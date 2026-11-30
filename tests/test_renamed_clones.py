import unittest
from ai.defect.data.clones import fingerprint
from ai.defect.data.audit import clean_training_records


class RenamedCloneTests(unittest.TestCase):
    def test_renaming_and_comments_preserve_repeated_names(self):
        self.assertEqual(fingerprint("int f(int x){return x+x;}"),
                         fingerprint("int add(int v){ /* two */ return v + v; }"))
        self.assertNotEqual(fingerprint("a + a"), fingerprint("a + b"))
        self.assertNotEqual(fingerprint("v + 1"), fingerprint("v + 2"))

    def test_heldout_filter_uses_code_only(self):
        train=[{"code":"int f(int x){return x;}","target":1},
               {"code":"int f(int x){return 1;}","target":0}]
        held=[{"code":"int g(int y){ return y; }"}]
        kept,counts=clean_training_records(train,held,code_key=fingerprint)
        self.assertEqual(kept,[train[1]])
        self.assertEqual(counts["overlap_records_removed"],1)
