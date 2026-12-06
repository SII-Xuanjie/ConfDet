import json
import unittest

from tokenizers import Tokenizer
from tokenizers.models import BPE

from tools.export_hf_model import canonical_tokenizer, initialize_scores


def special(content):
    return {"content": content, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}


class TokenizerExportTest(unittest.TestCase):
    def test_reused_id_survives_roundtrip(self):
        original = Tokenizer(BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")]))
        repaired, vocab, merges = canonical_tokenizer(json.loads(original.to_str()), {"2": special("<score_0>")})
        self.assertEqual(repaired.encode("<score_0>").ids, [2])
        self.assertEqual(repaired.encode("ab").ids, [0, 1])
        self.assertEqual(vocab, {"a": 0, "b": 1, "<score_0>": 2})
        self.assertEqual(merges, [])
        restored = Tokenizer.from_str(repaired.to_str())
        self.assertEqual(restored.get_vocab(), repaired.get_vocab())
        self.assertEqual(restored.encode("<score_0>").ids, [2])

    def test_initialize_scores_preserves_coordinate_ids(self):
        declared = {str(101 + i): special(f"<{i}>") for i in range(1000)}
        config = {"added_tokens_decoder": declared}
        initialize_scores(config)
        for i in range(101):
            self.assertEqual(declared[str(i)]["content"], f"<score_{i}>")
        for i in range(1000):
            self.assertEqual(declared[str(101 + i)]["content"], f"<{i}>")

    def test_initialize_scores_rejects_special_token_collision(self):
        declared = {str(101 + i): special(f"<{i}>") for i in range(1000)}
        declared["0"] = special("<eos>")
        with self.assertRaises(ValueError):
            initialize_scores({"added_tokens_decoder": declared})


if __name__ == "__main__":
    unittest.main()
