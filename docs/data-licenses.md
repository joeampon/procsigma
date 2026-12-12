# Data sources and their terms

Findings as of 12 December 2026. This is not legal advice; it records what each source's own
pages and files say, and what is still open.

## NIST TRC ThermoML Archive (measured VLE and LLE in `src/procsigma/data/`)

- The data.nist.gov record for the archive (https://data.nist.gov/od/id/mds2-2422) and its
  data.gov listing (https://catalog.data.gov/dataset/thermoml-data-archive) give the license as
  https://www.nist.gov/open/license and the access level as public.
- That license page says NIST data "generally are not subject to copyright protection within the
  United States", that users may modify the data and "copy and distribute such modifications",
  that modified works "should carry a notice stating that you changed the data", and that users
  should acknowledge NIST as the source. Standard Reference Data products are the exception and
  carry their own copyright notice; no such notice appears on the ThermoML archive.
- The record asks users to cite it (doi:10.18434/mds2-2422) and its paper
  (J. Comput. Chem. 2022, https://doi.org/10.1002/jcc.26842).
- The archive page (https://www.nist.gov/mml/acmd/trc/thermoml/thermoml-archive) says the files
  are available "with permission of the journal publishers".

What Procsigma does: ships extracted numbers (not the XML files or article text), cites every
paper by DOI and the archive by its DOI, and names NIST/TRC as the source in the data READMEs.
Still to do: cite the 2022 J. Comput. Chem. paper in the data READMEs. Open question: rights
outside the US (for example EU database rights) were not checked.

## ChemSep tables (NRTL and Peng-Robinson binary parameters, read through `thermo`)

- In the `thermo` 0.6.0 wheel from PyPI, the folder `thermo/Interaction Parameters/ChemSep/`
  holds the tables and a file `Artistic_license_2_0.txt` (Artistic License 2.0). The header of
  `nrtl.ipd` reads "Copyright 2008 Harry Kooijman and Ross Taylor" and says the NRTL values are
  DECHEMA values at 1 atm. `thermo`'s own code is MIT-licensed.
- chemsep.org says ChemSep LITE "may be used for any purpose"
  (http://chemsep.org/program/distribution.html) but names no license for the data on that page.
  Its download and FAQ pages could not be read from here, so the Artistic 2.0 statement was not
  confirmed on ChemSep's own site.

What Procsigma does: loads the tables at run time from `thermo`. One exception: the B1 parameter
file (`benchmarks/params/b1_ethanol_water_column.yaml`) contains the ethanol-water NRTL values,
converted from cal/mol to kelvin. Artistic 2.0 allows this with conditions: keep the copyright
notice, include the license text, and mark changed values as changed. That file does not yet
carry the notice; adding it changes its pinned SHA-256, so it needs the owner's decision.

## Perry's Handbook DIPPR-101 coefficients (via `chemicals`)

The B1 parameter file also copies vapor pressure coefficients from Perry's Chemical Engineers'
Handbook, 8th ed., Table 2-8, as shipped in `chemicals` (MIT). Whether that table may be
redistributed was not checked.
