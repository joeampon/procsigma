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

## Vapor pressure and heat of vaporization: Procsigma's fits to CoolProp (default)

`src/procsigma/data/pure_open.json` holds DIPPR-101 vapor pressure and DIPPR-106 heat of
vaporization coefficients for 124 pure compounds. They are Procsigma's own least-squares fits
(`scripts/fit_open_pure_coefficients.py`) to saturation pressures and heats of vaporization
computed with CoolProp 8.1.0 from each fluid's reference equation of state. No coefficient is
copied from a handbook or databank.

- **CoolProp** is MIT licensed ("Copyright (c) 2012-2018 Ian H. Bell and other CoolProp
  developers", LICENSE file in the installed `coolprop` 8.1.0 package). Procsigma uses it to
  generate the fitted values and in tests; it ships no CoolProp code or EOS coefficients.
- Each compound records the EOS it was fitted to by CoolProp's citation key. For the B1
  components: ethanol, Schroeder, Penoncello and Schroeder, J. Phys. Chem. Ref. Data 43 (2014)
  043102 (`Schroeder-JPCRD-2014`); water, IAPWS-95, Wagner and Pruss, J. Phys. Chem. Ref.
  Data 31 (2002) 387 (`Wagner-JPCRD-2002`). Values computed from a published equation are
  used, not the papers' text or tables.
- These fits are part of Procsigma (Apache-2.0). The data README and this page credit
  CoolProp and the EOS papers.

Each fit's sigma combines, in quadrature, the reference EOS's own uncertainty and the fit's
RMS deviation from the EOS (the larger of the whole fitted range and 0.5 to 0.9 Tc). The EOS
uncertainty, and where it comes from, is recorded per compound:

- Ethanol: 1 % for both properties. Schroeder et al. state vapor pressure and saturated vapor
  density to within ±1 % at 300 K and above and give no heat of vaporization uncertainty, so
  the vapor pressure value is used (by Clausius-Clapeyron, Hvap inherits it). Measured heats of
  vaporization at the normal boiling point (NIST WebBook: 38.56, 38.7 and 38.8 kJ/mol) sit 0.9
  to 1.5 % below the EOS, which supports about 1 %. Resulting sigma: vapor pressure 1.0 %, heat
  of vaporization 1.1 %.
- Water: 0.2 % and 0.5 %, assumed. IAPWS gives IAPWS-95's own uncertainties only in figures
  (Release R6-95(2018) Fig. 4; Advisory Note No. 1, 2003), which were not read; they are
  expected to be smaller. Resulting sigma: 0.23 % and 0.52 %.
- Every other compound: 1 % assumed for both, until its EOS paper is checked.

For ethanol and water between 300 and 400 K, the new vapor pressure fits are closer to the EOS
than Perry's were (largest deviation 0.25 % and 0.10 %, against 0.65 % and 0.21 % for Perry's).
That is closeness to the EOS, not to the truth: for ethanol both are well inside the EOS's own
±1 %. The reason for the change is the license, not accuracy.

Pseudo-pure fluids in CoolProp (Air, SES36 and the R404A, R407C, R410A and R507A refrigerant
blends) are left out, since a single vapor pressure curve is meaningless for a mixture. So are
ortho and para hydrogen and deuterium, which CoolProp keys by a non-standard CAS number that no
component lookup reaches; normal hydrogen and deuterium are kept.

The B1 parameter file's checksum covers its vapor pressure block, not the heat of
vaporization, which B1 reads from `pure_open.json` and which sets most of B1's duty error bar.

## Perry's Handbook tables (via `chemicals`): no longer shipped, read at run time only

Perry's Chemical Engineers' Handbook, 8th ed., Table 2-8 (DIPPR-101 vapor pressure) and
Table 2-150 (DIPPR-106 heat of vaporization) are distributed in `chemicals` (MIT). The MIT
license covers the `chemicals` code; it cannot grant rights to a table that the `chemicals`
authors do not own.

What the two publishers' own pages say (checked 12 December 2026):

- **McGraw Hill** (publisher of Perry's), permissions page
  <https://www.mheducation.com/about-us/policy-center/permissions.html>: material from its
  publications may not be reproduced without its consent; requests for "pages, figures, images,
  excerpts" go through the Copyright Clearance Center; McGraw Hill content may not be posted
  on open-access websites; material that a book credits to another source needs permission
  from that source instead. The page has no exception for tables or small excerpts.
- **AIChE DIPPR 801** (the usual source of DIPPR-101 coefficients), web access user agreement
  <https://www.aiche.org/sites/default/files/docs/pages/aiche_dipprwebcontract_3.pdf>,
  section 3: licensees use the database "for internal use only" and may not "publish any
  individual contents", which it lists as including "correlations or correlation
  coefficients"; "a separate license granting permission for 3rd party distribution may be
  obtained". These clauses were read through a text extraction of the PDF; open the PDF
  before relying on the exact wording.

What Procsigma does now: the B1 parameter file no longer holds Perry's coefficients, and no
file in the repository does (`psat_sigma.json` and `hvap_sigma.json` hold only Procsigma's
statistics of how far Perry's fits deviate from CoolProp). The code reads Perry's tables
from the installed `chemicals` package only in two cases:

- a compound with no CoolProp fit. Of the compounds Procsigma's data and tests use, that is
  only **1-butanol** (CoolProp has no 1-butanol EOS). No openly licensed replacement was found,
  so its vapor pressure and heat of vaporization still come from Perry's at run time.
  `Component.from_name(name, data="open_only")` refuses Perry's and falls back to a
  Lee-Kesler estimate, which is much less accurate;
- when asked for with `data="perrys"`.

The Perry's coefficients that earlier versions of the B1 parameter file held are still in this
repository's git history (commits before this change on `main`). Removing them from history
needs a history rewrite and a force-push of `main`, which is the owner's decision; this change
does not do it.

Open: a replacement for 1-butanol would need a fit to openly licensed measured vapor
pressures (for example from the ThermoML archive). The ideal-gas heat capacities come from
Poling, Prausnitz and O'Connell's tables (McGraw Hill) in `chemicals`, read at run time and not
shipped; their terms were not checked. This is a reading of the publishers' terms, not legal
advice.
