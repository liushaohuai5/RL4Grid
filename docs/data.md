# Data provenance and redistribution

This branch distributes simulator code and an analytic example. The wheel
does not include network arrays, profiles, trained policies, licenses for
solvers or research trajectories. The repository's MIT license applies to
the code. Historical commits may contain legacy datasets with their own
terms.

The private benchmark uses the following upstream material.

| Source | Use | Redistribution review |
|---|---|---|
| [PGLib-OPF at the source revision](https://github.com/power-grid-lib/pglib-opf/blob/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3/LICENSE) | Network and generator tables | CC BY 4.0 for data. Retain individual case notices and references. |
| [ARPA-E PERFORM, Sergi et al., OEDI 5772](https://data.openei.org/submissions/5772) | Five-minute actuals for ERCOT 2018 and MISO, NYISO and SPP 2019 | CC BY 4.0. Preserve [DOI 10.25984/1891136](https://doi.org/10.25984/1891136) and credit the data creators. |
| [PGLib-UC](https://github.com/power-grid-lib/pglib-uc/blob/master/LICENSE) | Normalized RTS-GMLC donor parameters for synthetic unit timing and ramps | CC BY 4.0 for data. Carry the relevant file-specific credits. |
| [WISPO-POP](https://github.com/WISPO-POP/SyntheticElectricNetworkModels) and [CSIRO Synthetic NEM](https://github.com/csiro-energy-systems/Synthetic-NEM-2000bus-Data) | Selected generator classifications | Both list CC BY 4.0. Preserve upstream notices for the actual files used. |
| [ACTIVSg200](https://github.com/MATPOWER/matpower/blob/80b6e16f760f58721ad31221c7287c28259cd4ad/data/case_ACTIVSg200.m) | Generator classifications | The case header specifies CC BY 4.0. |
| [IEEE RTS-96 Table 7](https://labs.ece.uw.edu/pstca/rts/rts96/Table-07.txt) | Generator classification cross-checks | No explicit redistribution grant was identified in this table. Resolve rights or omit and revalidate the affected derived fields before external distribution. |

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits sharing
and adaptation subject to its conditions. A future benchmark release needs
a per-file attribution record, original notices, source links, license links
and a description of changes. These include conversion of network matrices,
synthetic generator parameters and commitment, load scaling and mapping,
renewable siting and regional aggregation, and computed dispatch trajectories.
The resulting cases are synthetic scenarios. They do not represent observed
dispatch at the original substations. No redistribution clearance for the
combined dataset is asserted here.
