"""Record exact inputs, trained members and local-only evidence."""
from network import *
import hashlib


def inventory(names):
    files = set()
    arch = ROOT.parent / "mission_output/archive"
    for split in ("train", "dev"):
        files.add(arch / f"{split}.csv.gz")
        files.update(arch / f"{split}_{a}.npy" for a in ["phase", "y", "head", "u", "pos", "psi"])
        files.update(v16.GRID_CACHE / (k + ".npz") for k in Data(split).r.key.unique())
    rows = []
    for name in names:
        for f in (None, 0, 1, 2):
            if not weight(name, 17, f).is_file():
                continue
            for s in SEEDS:
                path = weight(name, s, f)
                ck = checkpoint(path)
                pred = (
                    (V20 / "predictions" if name in ("B0", "B1") else L)
                    / f'{dict(B0="Full",B1="wide").get(name,name)}_{s}{"" if f is None else "_fold"+str(f)}.npy'
                )
                files.update([path, pred])
                rows.append([name, s, f, ck["step"], ck["sample_sha"], str(path), str(pred)])
    files.update(L.glob("R*.npz"))
    pd.DataFrame(rows, columns="model seed fold steps sampler weights prediction".split()).to_csv(
        "members.csv", index=False
    )
    hashed = []
    for path in sorted(files):
        with path.open("rb") as stream:
            hashed.append([path, path.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest()])
    pd.DataFrame(hashed, columns=["file", "bytes", "sha256"]).to_csv("sha256.csv", index=False)


if __name__ == "__main__":
    inventory(sys.argv[1:])
