# Data

* `instances/ft06.txt` – Fisher & Thompson 6x6 instance (published optimum makespan 55), used as a sanity fixture.
* Random training / validation / test instances are generated on the fly from seeds (no files needed):
  training stream = the trainer's own RNG, validation = seeds 10000+, test = seeds 20000+.
* Classic benchmarks are **not** committed. Download them with
  `python scripts/download_benchmarks.py --names ft10 la16 ta01 ...` (source: JSPLIB,
  https://github.com/tamy0612/JSPLIB – check its terms before redistributing). They land in `data/benchmarks/` (git-ignored).
* Supported file formats: "standard" (`n m` + rows of `machine duration` pairs), Taillard original, OR-Library multi-instance.
