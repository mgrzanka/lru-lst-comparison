from random import random
import numpy as np

def _embedded_reber_grammar():
    word = "B"
    reber_grammar = {0:[("T", 1), ("P", 4)],
                     1:[("S", 1), ("X", 2)],
                     2:[("S", 3), ("X", 4)],
                     3:[("E", None), ("E", None)],
                     4:[("T", 4), ("V", 5)],
                     5:[("P", 2), ("V", 3)]}
    char = "T" if random() >= 0.5 else "P"
    word = word + char + "B"
    key = 0
    while key is not None:
        elements = reber_grammar[key][0] if random() >= 0.5 else reber_grammar[key][1]
        word += elements[0]
        key = elements[1]
    word = word + char + "E"
    return word

def get_data(size=256):
    onehot = []
    alphabet = {"T":[1, 0, 0, 0, 0, 0, 0,],
                "P":[0, 1, 0, 0, 0, 0, 0,],
                "E":[0, 0, 1, 0, 0, 0, 0,],
                "S":[0, 0, 0, 1, 0, 0, 0,],
                "B":[0, 0, 0, 0, 1, 0, 0,],
                "X":[0, 0, 0, 0, 0, 1, 0,],
                "V":[0, 0, 0, 0, 0, 0, 1,]}

    for _ in range(size):
        seq = []
        for char in _embedded_reber_grammar():
            seq.append(alphabet[char])
        onehot.append(np.array(seq, dtype=np.float32))
    return onehot
