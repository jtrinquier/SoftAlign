"""Regression fixture produced with NumPy 2.2.6, pickle protocol 5."""
import base64
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location(
    'import_models', Path(__file__).resolve().parents[1] / 'tools/import_models.py')
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)

class ModelConversion(unittest.TestCase):
    def test_numpy2_campaign_array(self):
        data = base64.b64decode(
            'gAWVnQAAAAAAAAB9lIwKcHJvamVjdGlvbpR9lIwBd5SME251bXB5Ll9jb3JlLm51bWVyaWOUjAtfZnJvbWJ1ZmZlcpSTlCiWEAAAAAAAAAAAAIA/AAAAwAAAQEAAAIBAlIwFbnVtcHmUjAVkdHlwZZSTlIwCZjSUiYiHlFKUKEsDjAE8lE5OTkr/////Sv////9LAHSUYksCSwKGlIwBQ5R0lFKUc3Mu')
        array = converter.load_campaign_params(data)['projection']['w']
        self.assertEqual(array.dtype, np.dtype('float32'))
        np.testing.assert_array_equal(array, [[1., -2.], [3., 4.]])
