"""MS2DeepScore 2 (dual-polarity checkpoint, v2.5.3 'ms2deepscore.safe.v1') forward pass in numpy, no torch.

The checkpoint is a torch zip; data.pkl is read with a restricted unpickler that only accepts OrderedDict and the torch
tensor-rebuild globals (no arbitrary code). Architecture from the embedded settings: input = [ionmode(pos=1),
precursor_mz/1000, 9900 bins (10-1000 Da, 0.1 Da, intensity**0.5, max per bin)] -> Linear 10000 + ReLU -> Linear 500 + ReLU.
Similarity = cosine between embeddings.
"""
import collections
import json
import pickle
import zipfile

import numpy as np
import scipy.sparse as sp


class _Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, z, root):
        super().__init__(f)
        self.z, self.root = z, root

    def find_class(self, mod, name):
        if (mod, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return self._rebuild
        if (mod, name) == ('torch', 'FloatStorage'):
            return 'float32'
        raise pickle.UnpicklingError(f'blocked global {mod}.{name}')

    def persistent_load(self, pid):
        _, dtype, key, _loc, _n = pid
        return _Storage(key, dtype)

    def _rebuild(self, st, offset, size, stride, *a):
        raw = np.frombuffer(self.z.read(f'{self.root}/data/{st.key}'), dtype=np.float32)
        n = int(np.prod(size)) if size else 1
        arr = raw[offset:offset + n] if tuple(stride) == tuple(np.cumprod((1,) + tuple(size[::-1]))[:-1][::-1]) else None
        if arr is None:
            arr = np.lib.stride_tricks.as_strided(raw[offset:], shape=size, strides=[s * 4 for s in stride]).copy()
        return arr.reshape(size)


class MS2DS:
    def __init__(self, path):
        z = zipfile.ZipFile(path)
        pk = [n for n in z.namelist() if n.endswith('data.pkl')][0]
        root = pk.rsplit('/', 1)[0]
        import io
        obj = _Unpickler(io.BytesIO(z.read(pk)), z, root).load()
        self.settings = json.loads(obj['settings_json'])
        sd = obj['state_dict']
        self.W1 = np.ascontiguousarray(sd['encoder.dense_layers.0.0.weight'].T)  # (in, 10000)
        self.b1 = sd['encoder.dense_layers.0.0.bias']
        self.W2 = np.ascontiguousarray(sd['encoder.embedding_layer.0.weight'].T)  # (10000, 500)
        self.b2 = sd['encoder.embedding_layer.0.bias']
        s = self.settings
        self.min_mz, self.max_mz, self.w = s['min_mz'], s['max_mz'], s['mz_bin_width']
        self.scale = s['intensity_scaling']
        self.nbins = int(round((self.max_mz - self.min_mz) / self.w))
        assert self.W1.shape[0] == self.nbins + 2, (self.W1.shape, self.nbins)

    def _rows(self, mzs, its, modes, precs):
        rows, cols, vals = [], [], []
        for i, (mz, it, mode, pr) in enumerate(zip(mzs, its, modes, precs)):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if len(it) and it.max() > 0:
                it = it / it.max()
            k = (mz >= self.min_mz) & (mz < self.max_mz) & (it > 0)
            b = ((mz[k] - self.min_mz) / self.w).astype(int) + 2
            v = it[k] ** self.scale
            if len(b):
                o = np.lexsort((-v, b)); b, v = b[o], v[o]
                first = np.r_[True, b[1:] != b[:-1]]
                b, v = b[first], v[first]          # max intensity per bin
            rows += [i] * (len(b) + 2); cols += [0, 1] + list(b); vals += [float(mode), float(pr) / 1000.0] + list(v)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(mzs), self.nbins + 2), dtype=np.float32)

    def embed(self, mzs, its, modes, precs, batch=4096):
        out = np.zeros((len(mzs), self.W2.shape[1]), np.float32)
        for s in range(0, len(mzs), batch):
            X = self._rows(mzs[s:s + batch], its[s:s + batch], modes[s:s + batch], precs[s:s + batch])
            h = np.maximum(X @ self.W1 + self.b1, 0)
            e = np.maximum(h @ self.W2 + self.b2, 0)
            out[s:s + batch] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        return out
