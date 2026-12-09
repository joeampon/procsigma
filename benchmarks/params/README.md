# Pinned parameter sets

One YAML file per benchmark, holding every parameter used in the shared-parameter (solver test)
run, each with its value, uncertainty and published reference. Each file's SHA-256 is recorded in
its spec under `parameters.shared_set.sha256`, so a silent change fails the tests.

No files yet: they are written when the parameter sources are chosen. Never copy values from Aspen
databanks or the Dortmund Data Bank into this folder.
