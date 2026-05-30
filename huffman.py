"""
Huffman Coding Core - Tree construction, encoding, and decoding.
"""

import heapq
import pickle
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Dict


@dataclass(order=True)
class HuffmanNode:
    freq: int
    char: Optional[bytes] = field(default=None, compare=False)
    left: Optional["HuffmanNode"] = field(default=None, compare=False)
    right: Optional["HuffmanNode"] = field(default=None, compare=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class HuffmanTree:
    def __init__(self):
        self.root: Optional[HuffmanNode] = None
        self.codes: Dict[bytes, str] = {}

    def build(self, freq_map: Dict[bytes, int]) -> None:
        """Build the Huffman tree from frequency map."""
        if not freq_map:
            raise ValueError("Frequency map is empty.")

        heap = [HuffmanNode(freq=f, char=ch) for ch, f in freq_map.items()]
        heapq.heapify(heap)

        # Edge case: single unique byte
        if len(heap) == 1:
            node = heapq.heappop(heap)
            self.root = HuffmanNode(freq=node.freq, left=node, right=None)
        else:
            while len(heap) > 1:
                left = heapq.heappop(heap)
                right = heapq.heappop(heap)
                merged = HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
                heapq.heappush(heap, merged)
            self.root = heapq.heappop(heap)

        self._generate_codes(self.root, "")

    def _generate_codes(self, node: Optional[HuffmanNode], code: str) -> None:
        if node is None:
            return
        if node.is_leaf:
            self.codes[node.char] = code if code else "0"
            return
        self._generate_codes(node.left, code + "0")
        self._generate_codes(node.right, code + "1")

    def encode_bytes(self, data: bytes) -> str:
        """Encode raw bytes to a binary string."""
        return "".join(self.codes[bytes([b])] for b in data)

    def decode_bits(self, bit_string: str, original_length: int) -> bytes:
        """Decode a binary string back to bytes."""
        result = bytearray()
        node = self.root
        for bit in bit_string:
            node = node.left if bit == "0" else node.right
            if node.is_leaf:
                result.append(node.char[0])
                node = self.root
                if len(result) == original_length:
                    break
        return bytes(result)

    def serialize(self) -> bytes:
        """Serialize the tree for storage in compressed file."""
        return pickle.dumps(self.root)

    @classmethod
    def deserialize(cls, data: bytes) -> "HuffmanTree":
        """Reconstruct tree from serialized bytes."""
        tree = cls()
        tree.root = pickle.loads(data)
        tree._generate_codes(tree.root, "")
        return tree


def compute_frequency(data: bytes) -> Dict[bytes, int]:
    """Compute byte-level frequency from raw data."""
    counter = Counter(data)
    return {bytes([b]): count for b, count in counter.items()}
