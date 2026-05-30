"""
Huffman Compression Web App — Flask Backend
"""

import os
import sys
import struct
import time
import uuid
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template

sys.path.insert(0, os.path.dirname(__file__))
from huffman import HuffmanTree, compute_frequency
from engine import compress, decompress

app = Flask(__name__)

BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
COMP_DIR   = BASE_DIR / "compressed"
DECOMP_DIR = BASE_DIR / "decompressed"

for d in [UPLOAD_DIR, COMP_DIR, DECOMP_DIR]:
    d.mkdir(exist_ok=True)

MAGIC = b"HUFF"
MAX_FILE_MB = 50
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024


def format_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def entropy_bits(freq_map):
    import math
    total = sum(freq_map.values())
    e = 0.0
    for c in freq_map.values():
        p = c / total
        if p > 0:
            e -= p * math.log2(p)
    return round(e, 4)


def average_code_length(codes, freq_map):
    total = sum(freq_map.values())
    return round(sum(len(c) * freq_map[s] / total for s, c in codes.items()), 4)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compress", methods=["POST"])
def compress_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    uid = uuid.uuid4().hex[:8]
    orig_name = Path(f.filename).name
    input_path = UPLOAD_DIR / f"{uid}_{orig_name}"
    f.save(str(input_path))

    output_path = COMP_DIR / f"{uid}_{orig_name}.huff"

    try:
        result = compress(str(input_path), str(output_path))

        # Compute extra stats
        data = input_path.read_bytes()
        freq_map = compute_frequency(data)
        tree = HuffmanTree()
        tree.build(freq_map)
        entropy = entropy_bits(freq_map)
        avg_len = average_code_length(tree.codes, freq_map)

        top_symbols = sorted(freq_map.items(), key=lambda x: -x[1])[:8]
        top_symbols_fmt = []
        for sym, cnt in top_symbols:
            ch = sym[0]
            label = chr(ch) if 32 <= ch < 127 else f"0x{ch:02X}"
            top_symbols_fmt.append({
                "symbol": label,
                "count": cnt,
                "pct": round(cnt / len(data) * 100, 1)
            })

        return jsonify({
            "success": True,
            "original_name": orig_name,
            "download_id": uid,
            "download_name": f"{orig_name}.huff",
            "original_size": result.original_size,
            "original_size_fmt": format_size(result.original_size),
            "compressed_size": result.compressed_size,
            "compressed_size_fmt": format_size(result.compressed_size),
            "savings_pct": round(result.savings_percent, 1),
            "ratio": round(result.ratio, 2),
            "elapsed": round(result.elapsed, 3),
            "unique_symbols": len(freq_map),
            "entropy": entropy,
            "avg_code_len": avg_len,
            "top_symbols": top_symbols_fmt,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if input_path.exists():
            input_path.unlink()


@app.route("/decompress", methods=["POST"])
def decompress_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not f.filename.endswith(".huff"):
        return jsonify({"error": "Only .huff files can be decompressed"}), 400

    uid = uuid.uuid4().hex[:8]
    orig_name = Path(f.filename).name
    input_path = UPLOAD_DIR / f"{uid}_{orig_name}"
    f.save(str(input_path))

    # Determine output name (strip .huff)
    restored_name = orig_name[:-5] if orig_name.endswith(".huff") else orig_name + ".restored"
    output_path = DECOMP_DIR / f"{uid}_{restored_name}"

    try:
        result = decompress(str(input_path), str(output_path))
        compressed_size = input_path.stat().st_size

        return jsonify({
            "success": True,
            "download_id": uid,
            "download_name": restored_name,
            "original_size": result.original_size,
            "original_size_fmt": format_size(result.original_size),
            "compressed_size": compressed_size,
            "compressed_size_fmt": format_size(compressed_size),
            "elapsed": round(result.elapsed, 3),
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if input_path.exists():
            input_path.unlink()


@app.route("/download/compressed/<uid>/<filename>")
def download_compressed(uid, filename):
    path = COMP_DIR / f"{uid}_{filename}"
    if not path.exists():
        return "File not found", 404
    return send_file(str(path), as_attachment=True, download_name=filename)


@app.route("/download/decompressed/<uid>/<filename>")
def download_decompressed(uid, filename):
    path = DECOMP_DIR / f"{uid}_{filename}"
    if not path.exists():
        return "File not found", 404
    return send_file(str(path), as_attachment=True, download_name=filename)


if __name__ == "__main__":
    print("\n Huffman Compression Web App")
    print("   Running at: http://localhost:5000\n")
    app.run(debug=True, port=5000)
