"""Run the same public API probes against the original Git cell and the maintained adapter."""
import json
import subprocess
import warnings

import h5py

from coverless_steg import H5Entry


def probe(cls):
    key = "000000000285"
    with h5py.File("dataset/fresh/SAM_test_a_noise.h5", "r") as f:
        source = {key: H5Entry(f[key], key)}
        sender = cls(source)
        a = sender.build_index()
        sender.build_index({"second": source[key]})
        try:
            prefix = sender.build_prefix_maps(a)[5]
        except KeyError as exc:
            prefix = repr(exc)
        print("A after B", prefix)
        for name, value in (("stability_ramp", False), ("n_bits", 3)):
            sender = cls(source)
            assert sender.embed("01101") == ([key], 5, 0)
            setattr(sender, name, value)
            payload = sender.embed("01101")
            fresh = cls(source, **{name: value})
            print(name, value, "index", sender.build_index(), "fresh", fresh.build_index(),
                  "sent", payload, "decoded", repr(fresh.extract(payload)))


if __name__ == "__main__":
    rev = "79d71bbe8419f39682f62243038b2eae2c155240"
    notebook = subprocess.check_output(["git", "show", rev + ":11_winning_adapters.ipynb"])
    ns = {}
    print(rev, "cell 3")
    with warnings.catch_warnings():
        exec("".join(json.loads(notebook)["cells"][3]["source"]), ns)
        warnings.simplefilter("always", RuntimeWarning)
        probe(ns["QuadraticMaskDCTAdapter"])

    from quadratic_adapters import QuadraticMaskDCTAdapter
    print("maintained")
    probe(QuadraticMaskDCTAdapter)
