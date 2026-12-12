# Measured liquid-liquid equilibrium data

Binary mutual solubilities extracted from the NIST TRC ThermoML Archive
(https://trc.nist.gov/ThermoML/) in the same way as the VLE data (see `../vle/README.md`):
every file holding the binary was parsed, and each data set whose only properties are
mole fractions in "Liquid mixture" phases, with temperature (and pressure) as the only
variables, was kept. Values are copied exactly as published; duplicate rows were dropped.
Each row is one liquid phase. `procsigma.data.load_lle` labels it "I" (richer in the first
component) or "II".

Almost all of these papers are about ternary or quaternary systems and report the binary
as the edge of their phase diagram or as a check of their method.

Archive: NIST TRC ThermoML Archive, listed under the NIST open license
(https://www.nist.gov/open/license); NIST asks users to cite it as doi:10.18434/mds2-2422
alongside the papers below. The files are hosted "with permission of the journal publishers".

## butanol_water_thermoml.csv (1-butanol + water)

51 rows, 17 studies, 288 to 366 K. Points near 362 to 366 K are at the three-phase
(heterogeneous azeotrope) temperature at about 101 kPa. One study gives no pressure.
SHA-256 `19fe71c00ada422cb8de2e198a520df3482181e19c06daa21523b97187a8d5cf`.

| DOI | Reference | Rows |
| --- | --- | --- |
| 10.1021/je700411p | Lladosa, Monton, Burguet, Munoz. J. Chem. Eng. Data 53 (2008) 108-115 | 10 |
| 10.1021/je5007218 | Narasigadu, Naidoo, Ramjugernath. J. Chem. Eng. Data 59 (2014) 3820-3824 | 6 |
| 10.1016/j.fluid.2007.07.011 | Chen, Lin. Fluid Phase Equilib. 259 (2007) 189-194 | 4 |
| 10.1016/j.jct.2014.07.021 | Gomis, Font, Saquete, Garcia-Cano. J. Chem. Thermodyn. 79 (2014) 242-247 | 4 |
| 10.1016/j.fluid.2018.10.021 | de Oliveira, Morgado, Boni, Roque, Pinto, Rabelo. Fluid Phase Equilib. 482 (2019) 48-63 | 4 |
| 10.1016/j.jct.2019.03.001 | Domanska, Wlazlo, Karpinska. J. Chem. Thermodyn. 134 (2019) 76-83 | 2 |
| 10.1016/j.jct.2012.04.017 | Domanska, Krolikowski. J. Chem. Thermodyn. 53 (2012) 108-113 | 2 |
| 10.1016/j.jct.2015.11.002 | Marciniak, Wlazlo, Gawkowska. J. Chem. Thermodyn. 94 (2016) 96-100 | 2 |
| 10.1021/je400501z | Gomis, Font, Saquete, Garcia-Cano. J. Chem. Eng. Data 58 (2013) 3320-3326 | 2 |
| 10.1016/j.fluid.2017.12.023 | Toikka, Trofimova, Samarov. Fluid Phase Equilib. 460 (2018) 17-22 | 2 |
| 10.1016/j.jct.2018.03.024 | Gomis, Saquete, Font, Garcia-Cano, Martinez-Castellanos. J. Chem. Thermodyn. 123 (2018) 38-45 | 2 |
| 10.1016/j.fluid.2019.04.020 | Smirnov, Sadaeva, Podryadova, Toikka. Fluid Phase Equilib. 493 (2019) 102-108 | 2 |
| 10.1021/acs.jced.6b00725 | Brits, Kouakou, Burger, Schwarz. J. Chem. Eng. Data 62 (2017) 1767-1775 | 2 |
| 10.1016/j.jct.2016.06.010 | Li, Feng, Wan, Huang, Zhang, Fang. J. Chem. Thermodyn. 101 (2016) 387-394 | 2 |
| 10.1016/j.fluid.2004.12.004 | Rehak, Vonka, Dreiseitlova. Fluid Phase Equilib. 230 (2005) 109-120 | 2 |
| 10.1016/j.fluid.2012.07.032 | Almeida, Waldrigui, Alves, de Oliveira, Aznar. Fluid Phase Equilib. 334 (2012) 97-105 | 2 |
| 10.1016/j.jct.2008.07.001 | Ghanadzadeh, Ghanadzadeh, Bahrpaima. J. Chem. Thermodyn. 40 (2008) 1666-1670 | 1 |

## Three-phase points (`procsigma.data.load_vlle`)

Only studies whose paper reports isobaric vapor-liquid-liquid equilibrium are used as
three-phase data. For now that is one study: Gomis, Font, Saquete, Garcia-Cano, J. Chem.
Thermodyn. 79 (2014) 242-247 (water + 1-butanol + p-xylene, VLLE at 101.3 kPa). Its binary
rows at 365.85 K and 101.3 kPa give the three-phase temperature. The rows near 362 K from
Lladosa et al. (2008) and 366 K from Brits et al. (2017) are not used as three-phase points:
the first paper reports VLE and LLE, not VLLE, and the second gives no pressure.

Vapor composition at that point: y(butanol) = 0.246, expanded uncertainty 0.02, read by hand
on 12 December 2026 from the ThermoML file of Gomis, Saquete, Font, Garcia-Cano,
Martinez-Castellanos, J. Chem. Thermodyn. 123 (2018) 38-45, doi:10.1016/j.jct.2018.03.024
(water + 1-butanol + 2-pentanol, VLLE at 101.3 kPa; first row, binary edge: 365.85 K,
0.021 and 0.362 butanol in the two liquids). The same group reports the same binary point in the
2014 paper, so it is counted once, under the 2014 study (`procsigma.data.VLLE_VAPOR`). The
2018 paper's own LLE rows at 303.15 K stay under its DOI.

Isobaric T-x-y data for the binary (Lladosa et al. 2008) are in data/vle/butanol_water_thermoml.csv.
