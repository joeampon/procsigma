# Measured vapor-liquid equilibrium data

Isobaric T-x-y data extracted from the NIST TRC ThermoML Archive
(https://trc.nist.gov/ThermoML/), which covers papers in J. Chem. Eng. Data, J. Chem.
Thermodyn., Fluid Phase Equilib., Thermochim. Acta and Int. J. Thermophys. from about 2003.
Values are copied exactly as published in each paper's ThermoML file; the files give no
uncertainties. Rows were collected by querying the archive for every file holding the
binary, parsing the XML in a browser and keeping all T-x-y data sets of the pure binary.
Each CSV was checked byte for byte against the SHA-256 computed at extraction.

Rows with x = 0 or 1 are pure-component boiling points and are not used in binary fits.

Several papers are about other systems and report the binary only as a check of their
apparatus (marked "check" below). They are kept because they are independent measurements,
but they are usually short and some are noisy.

Archive: NIST TRC ThermoML Archive, listed under the NIST open license
(https://www.nist.gov/open/license); NIST asks users to cite it as doi:10.18434/mds2-2422
alongside the papers below. The files are hosted "with permission of the journal publishers".

## ethanol_water_thermoml.csv

227 rows, 214 binary points, 12 studies.
SHA-256 `084b68990cc3716b77c1e18bb8f06b165a66558e32d7fb7569043fb6c794d1d5`.
(The first version of this file had 112 rows from 5 studies,
SHA-256 `9141c4e4a6be2bce94cc136cdd17a8fb9772dd811e1b48952dccaa719c9ed75b`.)

| DOI | Reference | Pressure, kPa | Rows |
| --- | --- | --- | --- |
| 10.1021/je2008704 | Kamihama, Matsuda, Kurihara, Tochigi, Oba. J. Chem. Eng. Data 57 (2012) 339-344 | 101.3 | 21 |
| 10.1021/je2005209 | Li, Zhu, Wang, Ran, Fu, Wang. J. Chem. Eng. Data 57 (2012) 696-700 | 101.32 | 15 |
| 10.1021/je900719z | Orchilles, Miguel, Vercher, Martinez-Andreu. J. Chem. Eng. Data 55 (2010) 1669-1674 | 100 | 15 |
| 10.1016/j.jct.2013.08.020 | Lai, Lin, Tu. J. Chem. Thermodyn. 68 (2014) 13-19 | 101.3 | 16 |
| 10.1016/j.fluid.2011.06.009 | Voutsas, Pamouktsis, Argyris, Pappa. Fluid Phase Equilib. 308 (2011) 135-141 | 13.15, 19.71, 32.86 | 45 |
| 10.1016/j.jct.2017.07.021 | Dias, Chiavone-Filho, Bernardo, Giulietti. J. Chem. Thermodyn. 115 (2017) 27-33 | 93.3-94.3 (each point at its own P) | 24 |
| 10.1016/j.fluid.2017.03.010 | Peng, Lu, Liu, Zhu. Fluid Phase Equilib. 448 (2017) 128-134 | 101.32 | 17 |
| 10.1016/j.fluid.2014.07.022 | Tsanas, Tzani, Papadopoulos, Detsi, Voutsas. Fluid Phase Equilib. 379 (2014) 148-156 | 101.3 | 7 |
| 10.1021/je3007138 | Liu, Lei, Wang, Li, Zhu. J. Chem. Eng. Data 57 (2012) 3532-3537 | 101.3 | 15 |
| 10.1021/acs.jced.6b00197 | Rojas, Salazar, Gil, Rodriguez. J. Chem. Eng. Data 61 (2016) 3109-3115 (check) | 101.3 | 15 |
| 10.1021/je200655s | Huang, Yao, Zhao, Liu. J. Chem. Eng. Data 56 (2011) 3914-3919 (check) | 50.66 | 16 |
| 10.1021/acs.jced.7b00827 | Wang, Ou, Sun, Tong, Gao, Huang, Shao, Leng. J. Chem. Eng. Data 63 (2018) 1220-1227 (check) | 101.3, 19.71 | 21 |

## methanol_water_thermoml.csv

79 rows, 71 binary points, 5 studies.
SHA-256 `64fb85a75bfbd24244054c5cc6c8f16002d0cf4c23d0794d18c57ef5462ca0e4`.

| DOI | Reference | Pressure, kPa | Rows |
| --- | --- | --- | --- |
| 10.1021/je300613v | Yang et al. J. Chem. Eng. Data 57 (2012) 2696 | 37.5, 66.52 | 32 |
| 10.1021/je200341c | Yang, Ma, Yin. J. Chem. Eng. Data 56 (2011) 3747 | 101.32 | 15 |
| 10.1016/j.jct.2019.01.004 | Lu et al. J. Chem. Thermodyn. 132 (2019) 289 | 101.3 | 11 |
| 10.1021/acs.jced.9b00306 | Yang et al. J. Chem. Eng. Data 64 (2019) 4256 (check) | 101.3 | 11 |
| 10.1016/j.jct.2019.05.005 | Zhang et al. J. Chem. Thermodyn. 136 (2019) 132 (check) | 101.3 | 10 |

## Butanol-water (for benchmark B2)

The archive holds almost no binary VLE for 1-butanol + water, so B2 cannot use this
pipeline yet. It does hold liquid-liquid data (10.1021/je400501z,
10.1016/j.jct.2018.03.024, 10.1016/j.jct.2016.04.013), which is the next step once LLE is in
the property engine.
