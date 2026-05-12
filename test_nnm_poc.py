import unittest

from nnm_poc import TinyNNM, XOR_DATA


class TinyNNMTest(unittest.TestCase):
    def test_learns_xor(self) -> None:
        model = TinyNNM()
        stats = model.train(epochs=10_000, learning_rate=0.7)

        self.assertLess(stats.final_loss, 0.05)
        for inputs, target in XOR_DATA:
            prediction = model.predict(inputs)
            self.assertEqual(int(prediction >= 0.5), int(target))


if __name__ == "__main__":
    unittest.main()

