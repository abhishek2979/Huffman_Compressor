"""
Compression Engine - Handles file/image compression and decompression.

Compressed file format (.huff):
  [4 bytes]  magic number: b'HUFF'
  [4 bytes]  original file size (uint32)
  [4 bytes]  tree data size (uint32)
  [N bytes]  serialized Huffman tree
  [4 bytes]  number of valid bits in last byte (uint8 stored as uint32)
  [M bytes]  compressed bitstream
"""

import os
import struct
import time
from pathlib import Path
from typing import Callable, Optional

from huffman import HuffmanTree, compute_frequency

MAGIC = b"HUFF"


class CompressionResult:
    def __init__(
        self,
        original_size: int,
        compressed_size: int,
        elapsed: float,
        output_path: str,
    ):
        self.original_size = original_size
        self.compressed_size = compressed_size
        self.elapsed = elapsed
        self.output_path = output_path

    @property
    def ratio(self) -> float:
        if self.compressed_size == 0:
            return 0.0
        return self.original_size / self.compressed_size

    @property
    def savings_percent(self) -> float:
        if self.original_size == 0:
            return 0.0
        return (1 - self.compressed_size / self.original_size) * 100

    def __str__(self) -> str:
        return (
            f"Original : {self.original_size:,} bytes\n"
            f"Compressed: {self.compressed_size:,} bytes\n"
            f"Ratio    : {self.ratio:.2f}x\n"
            f"Savings  : {self.savings_percent:.1f}%\n"
            f"Time     : {self.elapsed:.3f}s\n"
            f"Output   : {self.output_path}"
        )


class DecompressionResult:
    def __init__(self, original_size: int, elapsed: float, output_path: str):
        self.original_size = original_size
        self.elapsed = elapsed
        self.output_path = output_path

    def __str__(self) -> str:
        return (
            f"Restored : {self.original_size:,} bytes\n"
            f"Time     : {self.elapsed:.3f}s\n"
            f"Output   : {self.output_path}"
        )


def _bits_to_bytes(bit_string: str) -> tuple[bytes, int]:
    """Pack a binary string into bytes. Returns (packed_bytes, valid_bits_in_last_byte)."""
    pad = (8 - len(bit_string) % 8) % 8
    padded = bit_string + "0" * pad
    valid_bits = 8 if pad == 0 else 8 - pad
    result = bytearray()
    for i in range(0, len(padded), 8):
        result.append(int(padded[i : i + 8], 2))
    return bytes(result), valid_bits


def _bytes_to_bits(data: bytes, valid_bits_last: int) -> str:
    """Unpack bytes back to a binary string, respecting padding."""
    bits = "".join(f"{b:08b}" for b in data)
    if valid_bits_last < 8:
        bits = bits[: -(8 - valid_bits_last)]
    return bits


def compress(
    input_path: str,
    output_path: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> CompressionResult:
    """Compress a file using Huffman coding."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path is None:
        output_path = str(input_path) + ".huff"

    start = time.perf_counter()

    # Read input
    data = input_path.read_bytes()
    original_size = len(data)

    if original_size == 0:
        raise ValueError("Input file is empty.")

    # Build Huffman tree
    freq_map = compute_frequency(data)
    tree = HuffmanTree()
    tree.build(freq_map)

    # Encode
    bit_string = tree.encode_bytes(data)
    packed, valid_bits = _bits_to_bytes(bit_string)

    # Serialize tree
    tree_bytes = tree.serialize()

    # Write compressed file
    with open(output_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">I", original_size))
        f.write(struct.pack(">I", len(tree_bytes)))
        f.write(tree_bytes)
        f.write(struct.pack(">I", valid_bits))
        f.write(packed)

    elapsed = time.perf_counter() - start
    compressed_size = os.path.getsize(output_path)

    return CompressionResult(original_size, compressed_size, elapsed, output_path)


def decompress(
    input_path: str,
    output_path: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> DecompressionResult:
    """Decompress a .huff file."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path is None:
        stem = str(input_path)
        if stem.endswith(".huff"):
            output_path = stem[:-5]
        else:
            output_path = stem + ".restored"

    start = time.perf_counter()

    with open(input_path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError("Not a valid .huff file (bad magic number).")

        original_size = struct.unpack(">I", f.read(4))[0]
        tree_size = struct.unpack(">I", f.read(4))[0]
        tree_bytes = f.read(tree_size)
        valid_bits = struct.unpack(">I", f.read(4))[0]
        packed = f.read()

    # Reconstruct tree
    tree = HuffmanTree.deserialize(tree_bytes)

    # Decode
    bit_string = _bytes_to_bits(packed, valid_bits)
    data = tree.decode_bits(bit_string, original_size)

    Path(output_path).write_bytes(data)

    elapsed = time.perf_counter() - start
    return DecompressionResult(original_size, elapsed, output_path)
