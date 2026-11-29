# Third-Party Notices

This project uses the public EHRSQL benchmark and schema:

- Lee et al., "EHRSQL: A Practical Text-to-SQL Benchmark for Electronic Health Records", NeurIPS 2022.
- Upstream repository: https://github.com/glee4810/EHRSQL

The SQLite databases are not redistributed in this repository. Download the
preprocessed databases from the upstream project and place them under `EHRSQL/`.
The benchmark documentation notes that patient values are shuffled and are not
linked to original records.

The project code is provided for coursework and research demonstration. Review
the upstream dataset terms before reusing the benchmark or derived data.
