"""The checkpoint reader (safetensors files, code tables) and the small helpers the other checkpoint modules share."""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

import model_sections as S


NVFP4 = S.NVFP4
VALUES_PER_JOB = 1 << 22
TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "Q6_K": 14, "BF16": 30}
E4M3 = S.fp8_e4m3_table()          # a code byte -> its float32 value (the two NaN codes are NaN)
FP8_BLOCK = 128                     # Qwen's FP8 checkpoints: one `weight_scale_inv` per 128 x 128 block


def fp8_block_dequant(codes: np.ndarray, scales: np.ndarray, rows, ne0: int) -> np.ndarray:
    """E4M3 codes of the matrix rows `rows` (their row indices) times their 128 x 128 blocks' scales, as float32."""
    rows = np.asarray(rows)
    sr = scales[rows // FP8_BLOCK]                                     # [n, blocks along the row]
    return E4M3[codes] * np.repeat(sr, FP8_BLOCK, axis=1)[:, :ne0]


def fp8b_rows(codes_at, scales_at, n_rows: int, ne0: int, row0: int, rows: int) -> np.ndarray:
    """Rows [row0, row0 + rows) of an E4M3 [n_rows][ne0] matrix with its 128 x 128 block scales, as float32. `codes_at`
    (path, offset); `scales_at` (path, offset, "F32" or "BF16")."""
    (wp, wo), (sp, so, sdt) = codes_at, scales_at
    sshape = (-(-n_rows // FP8_BLOCK), -(-ne0 // FP8_BLOCK))
    ns = sshape[0] * sshape[1]
    sc = (np.fromfile(sp, dtype="<f4", count=ns, offset=so) if sdt == "F32"
          else S._bf16_to_f32(np.fromfile(sp, dtype="<u2", count=ns, offset=so))).reshape(sshape)
    codes = np.fromfile(wp, dtype=np.uint8, count=rows * ne0, offset=wo + row0 * ne0).reshape(rows, ne0)
    return fp8_block_dequant(codes, sc, np.arange(row0, row0 + rows), ne0)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
CSF_FIXED, CSF_EXC = ".nvfp4_csf_fixed", ".nvfp4_csf_exceptions"


class Checkpoint:
    """The safetensors files of a checkpoint directory: name -> (path, absolute offset, dtype, shape, bytes)."""

    def __init__(self, d, side: dict[str, str] | None = None, single: bool = False):
        """`side`: files beside the shards whose tensor names carry no prefix of their own, each mapped to the prefix
        its names get here (Inkling's `mtp.safetensors` -> `mtp.`). `single`: the checkpoint is one model.safetensors."""
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        self.files = sorted(self.dir.glob("*.safetensors")) + sorted(self.dir.glob("tensors/*.safetensors"))
        shard = r"model\.safetensors" if single else r"model-\d+-of-\d+\.safetensors"
        # the shards: by their names, or the files model.safetensors.index.json maps tensors to
        index = self.dir / "model.safetensors.index.json"
        listed = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values()) if index.is_file() else set()
        self.shards = [p for p in self.files if re.fullmatch(shard, p.name) or p.name in listed]
        if not self.shards and not single:   # a checkpoint of one file (no index, no numbered shards)
            self.shards = [p for p in self.files if p.name == "model.safetensors"]
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no model-NNNNN-of-NNNNN.safetensors shards")
        side = side or {}
        self.t, self.order = {}, []
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            items = sorted(((side.get(p.name, "") + k, v) for k, v in head.items() if k != "__metadata__"),
                           key=lambda kv: kv[1]["data_offsets"][0])
            for k, v in items:
                if k in self.t:
                    raise S.ConvertError(f"{p.name}: duplicate tensor {k}")
                a, b = v["data_offsets"]
                self.t[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
                if p in self.shards:
                    self.order.append(k)
                elif not SKIP.match(k):
                    raise S.ConvertError(f"{p.name} is not a model-NNNNN-of-NNNNN shard and holds {k}, which would be "
                                         "dropped; only the n-gram table, drafter and vision tensors may live there")

    def raw(self, name) -> np.ndarray:
        p, off, _, _, n = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def values(self, name) -> np.ndarray:
        """A BF16, F32 or I64 tensor as float32 (int64 for I64), shaped."""
        p, off, dt, shape, n = self.t[name]
        raw = self.raw(name)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").reshape(shape)
        if dt == "I64":
            return raw.view("<i8").reshape(shape)
        raise S.ConvertError(f"{name} is {dt}")

    def need(self, name, dtype, shape=None):
        if name not in self.t:
            raise S.ConvertError(f"the checkpoint has no {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt != dtype or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape) if shape else ''}")


bounded_imap = S.bounded_imap


# read for the metadata or written elsewhere (experts, the n-gram table); the drafter and vision come from the base pack
SKIP = re.compile(r"^(mtp\.|model\.visual\.|model\.language_model\.layers\.\d+\.(mlp\.experts\.|ple\.ple_embedding\.))")


def f32(v) -> float:
    return float(np.float32(v))
