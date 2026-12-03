# -*- coding: utf-8 -*-
import unittest

from src.data.build_dataset import split_train_val


def _entries(*names):
    return [(name, []) for name in names]


class SplitTrainValTests(unittest.TestCase):
    def test_prefixed_groups_use_stratified_split(self):
        val = split_train_val(_entries(*(f"car_{i:04d}" for i in range(10))))
        self.assertEqual(len(val), 2)
        self.assertTrue(all(name.startswith("car_") for name in val))

    def test_unprefixed_names_fall_back_to_random_split(self):
        val = split_train_val(_entries(*(f"{i:08x}" for i in range(10))))
        self.assertEqual(len(val), 2)

    def test_distinct_single_groups_fall_back_to_random_split(self):
        val = split_train_val(_entries(*(f"prefix{i}_1" for i in range(5))))
        self.assertEqual(len(val), 1)

    def test_single_image_has_no_validation(self):
        self.assertEqual(split_train_val(_entries("only")), set())


if __name__ == "__main__":
    unittest.main()
