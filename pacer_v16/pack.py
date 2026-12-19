"""Stream released records into canonical packed shot words with BSD tar."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CHECKSUMS = {
    "MAIN": (674609694, "6a860c9b6d6e268db5130536759429cf"),
    "FAST": (20547048, "ce6623dfb866bee505fef92bd78a545c"),
}


def inventory(archive, series):
    size, md5 = CHECKSUMS[series]
    if archive.stat().st_size != size:
        raise ValueError(f"released size mismatch: {archive}")
    with archive.open("rb") as data:
        if hashlib.file_digest(data, "md5").hexdigest() != md5:
            raise ValueError(f"released MD5 mismatch: {archive}")
    listing = subprocess.check_output(["tar", "-tvf", str(archive)], text=True)
    members = []
    for line in listing.splitlines():
        if line.startswith("d"):
            continue
        fields = line.split(maxsplit=8)
        if not line.startswith("-") or not re.fullmatch(
                rf"{series}_DATASETS/{series}_DATASET_\d+\.csv", fields[-1]):
            raise ValueError(f"unexpected archive member: {line}")
        members.append((int(fields[4]), fields[-1]))
    return members


def run_shard(archive, series, entries, directory, executable):
    directory.mkdir()
    listing = directory / "inventory.tsv"
    listing.write_text("".join(f"{size}\t{name}\n" for size, name in entries))
    command = ["tar", "-xOqf", str(archive), *[name for _, name in entries]]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as tar:
        checked = subprocess.run([str(executable), str(listing), str(directory), series],
                                 stdin=tar.stdout, check=False)
        tar.stdout.close()
        extraction = tar.wait()
    if checked.returncode or extraction:
        raise RuntimeError(f"failed to pack shard from {archive}")


def copy_verified(shards, members, output):
    rows, origins = {}, {}
    fields = None
    for shard in shards:
        with (shard / "members.tsv").open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields = reader.fieldnames
            for row in reader:
                member = row["member"]
                if member in rows:
                    raise ValueError(f"duplicate packed member: {member}")
                origins[member] = shard / row["packed_file"]
                rows[member] = row
    if set(rows) != {name for _, name in members}:
        raise ValueError("packed members do not match verified archive")
    with (output / "members.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for i, (_, name) in enumerate(members):
            filename = f"words_{i}.u32"
            shutil.copyfile(origins[name], output / filename)
            writer.writerow({**rows[name], "packed_file": filename})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("series", choices=["MAIN", "FAST"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    members = inventory(args.archive, args.series)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="packed-shards-", dir=args.output.parent) as filename:
        tmp = Path(filename)
        executable = tmp / "ingest"
        subprocess.run(["c++", "-std=c++20", "-O3", str(HERE / "ingest.cpp"), "-o", str(executable)],
                       check=True)
        group_size = (len(members) + args.jobs - 1) // args.jobs
        groups = [members[i:i + group_size] for i in range(0, len(members), group_size)]
        shards = [tmp / f"shard_{i}" for i in range(len(groups))]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(run_shard, args.archive, args.series, group, shard, executable)
                    for group, shard in zip(groups, shards)]
            for job in jobs:
                job.result()
        copy_verified(shards, members, args.output)


if __name__ == "__main__":
    main()
