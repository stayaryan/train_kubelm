from dataclasses import replace
import unittest

from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.services.create_next_token_sequences import create_next_token_sequences


class NextTokenSequenceTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(read_loader_config(), context_length=3, sequence_mode="document")

    def test_every_pair_once_without_crossing_documents_or_wrapping(self):
        documents = [[1, 2, 3, 4, 5, 6, 7, 8], [20, 21]]
        windows = list(create_next_token_sequences(documents, self.config))
        pairs = [
            (input_id, target_id)
            for inputs, targets in windows
            for input_id, target_id in zip(inputs, targets)
            if target_id != self.config.ignore_index
        ]
        self.assertEqual(pairs, [(i, i + 1) for i in range(1, 8)] + [(20, 21)])
        self.assertEqual(windows[-2], ([7, 0, 0], [8, -100, -100]))
        self.assertEqual(windows[-1], ([20, 0, 0], [21, -100, -100]))

    def test_custom_context_padding_and_loss_mask_are_used(self):
        config = replace(self.config, context_length=4, pad_token_id=9, ignore_index=-7)
        self.assertEqual(
            list(create_next_token_sequences([[1, 2, 3]], config)),
            [([1, 2, 9, 9], [2, 3, -7, -7])],
        )

    def test_one_token_document_warns_without_joining_the_next_document(self):
        with self.assertWarnsRegex(RuntimeWarning, "fewer than two tokens"):
            windows = list(create_next_token_sequences([[1], [2, 3]], self.config))
        self.assertEqual(windows, [([2, 0, 0], [3, -100, -100])])


if __name__ == "__main__":
    unittest.main()
