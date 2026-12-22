"""Optional reconstruction using local public LibriSpeech and public model files.

No downloading, uploading or transcript writing. Destination must be new.
"""

from pathlib import Path
from importlib.metadata import version
import argparse, hashlib, json
import numpy as np


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locate(directory, expected):
    wanted = set(expected)
    found = {}
    for p in directory.rglob("*.flac"):
        if not p.is_file():
            continue
        h = digest(p)
        if h in wanted:
            found[h] = p
            if len(found) == len(wanted):
                break
    if len(found) != len(wanted):
        raise ValueError(
            f"Found {len(found)} of {len(wanted)} matching files. Use the original test-other FLAC files."
        )
    return [found[h] for h in expected]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "audio", type=Path, help="directory of extracted test-other FLAC files"
    )
    ap.add_argument("tiny", type=Path, help="CTranslate2 faster-whisper tiny.en")
    ap.add_argument("small", type=Path, help="CTranslate2 faster-whisper small.en")
    ap.add_argument("dest", type=Path, help="new .npz path for scores, keep local")
    args = ap.parse_args()
    if args.dest.exists() or args.dest.suffix != ".npz":
        ap.error("specify a new .npz path")
    cfg = json.loads(Path(__file__).with_name("inputs.json").read_text())
    files = locate(args.audio, cfg["flac"])
    print("Found", len(files), "public test clips by hash", flush=True)
    folders = {"q": args.tiny, "p": args.small}
    for k, path in folders.items():
        for name, expected in cfg["whisper"][k].items():
            if digest(path / name) != expected:
                raise ValueError(f"Different model file for {k}, {name}")
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio, pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    print(
        {
            n: version(n)
            for n in ("ctranslate2", "faster-whisper", "numpy", "tokenizers", "av")
        },
        flush=True,
    )
    models = {
        k: WhisperModel(
            str(folder),
            device="cpu",
            cpu_threads=3,
            compute_type="float32",
            local_files_only=True,
        )
        for k, folder in folders.items()
    }
    for m in models.values():
        tok = Tokenizer(m.hf_tokenizer, False)
        assert (list(tok.sot_sequence), tok.no_timestamps, tok.eot) == (
            [50257],
            50362,
            50256,
        )
    for i in range(50257):
        assert models["q"].hf_tokenizer.id_to_token(i) == models[
            "p"
        ].hf_tokenizer.id_to_token(i)
    base = [50257, 50362]
    suppress = [-1] + list(range(50257, 51864))

    def run(k, enc, pre, out):
        r = models[k].model.generate(
            enc,
            [pre],
            beam_size=1,
            max_length=2 * max(out, 2),
            return_logits_vocab=True,
            suppress_blank=(len(pre) == 2),
            suppress_tokens=suppress,
        )[0]
        x = np.array(r.logits, dtype=np.float32)[0]
        assert x.ndim == 2 and x.shape[1] == 51864 and np.all(np.isfinite(x))
        seq = r.sequences_ids[0]
        assert seq[: len(pre) - 2] == pre[2:]
        assert x.argmax(1).tolist()[len(pre) - 2 : len(seq)] == seq[len(pre) - 2 :]
        x[x == np.finfo(np.float32).min] = -np.inf
        return x, seq

    rows = {"q": [], "p": []}
    for i, path in enumerate(files):
        audio = decode_audio(str(path))
        feats = pad_or_trim(models["p"].feature_extractor(audio), length=3000)
        enc = {k: m.encode(feats) for k, m in models.items()}
        target, seq = run("p", enc["p"], base, 6)
        forced, fseq = run("q", enc["q"], base + seq[:6], 6)
        assert fseq[: len(seq)] == seq
        # First-step suppression differs under a forced prefix in this CT2 version.
        assert set(np.where(~np.isfinite(target[0]) & np.isfinite(forced[0]))[0]) == {
            220,
            50256,
        }
        forced[0, [220, 50256]] = -np.inf
        for j, t in enumerate(seq[:6]):
            q, p = forced[j], target[j]
            assert np.array_equal(np.isfinite(p), np.isfinite(q)) and p.argmax() == t
            if i == 0:
                for k, orig in [("q", q), ("p", p)]:
                    replay, _ = run(k, enc[k], base + seq[:j], j + 1)
                    finite = np.isfinite(orig)
                    assert np.array_equal(np.isfinite(replay[j]), finite)
                    assert (
                        float(np.max(np.abs(orig[finite] - replay[j, finite]))) < 0.01
                    )
                    assert replay[j].argmax() == orig.argmax()
            rows["p"].append(p)
            rows["q"].append(q)
        if (i + 1) % 10 == 0:
            print(i + 1, "clips", flush=True)
    arrays = {k + "_logits": np.stack(v) for k, v in rows.items()}
    assert all(v.shape == (198, 51864) for v in arrays.values())
    with args.dest.open("xb") as f:
        np.savez(f, **arrays)
    for k, a in arrays.items():
        h = hashlib.sha256(a.tobytes()).hexdigest()
        print(
            k,
            h,
            "reference bytes match" if h == cfg["scores"][k] else "different bytes",
        )
    print("archive", digest(args.dest))
    print(
        "Exact replay scripts require the original archive digest. For another build use on_your_data.py."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
