# Data provenance and license scope

Checked: 12 December 2026.

## Public portfolio release

The repository's original code, documentation and authored synthetic demo fixtures are
licensed under MIT; see LICENSE. Third-party dependencies keep their own licenses.
The default app uses fictional engines, illustrative LLP limits/costs, hand-authored health
RUL fixtures, and mathematical sensor curves. These fixtures are implemented in svf/health.py
and svf/fleet.py. They are not NASA measurements or predictions extracted from a NASA-trained model.
No accuracy claim is made for synthetic health fixtures. Names resembling aircraft/engine
identifiers are illustrative; this project does not imply NASA, airline or OEM endorsement.

## Optional NASA research workflow

NASA's catalog currently says **License not specified** for C-MAPSS. Public availability is
not presented here as a grant to relicense or redistribute it under MIT. To avoid unresolved
redistribution questions, this public repository excludes:

- Original FD001 training/test/RUL files.
- The locally trained joblib model and its model manifest.
- Historical experiment reports containing dataset-derived outputs.

No claim is made that a separate dataset permission has been obtained. Users who choose
the optional research mode acquire the data from the official source, review applicable
terms, retain the original archive documentation, and train locally. The MIT license on
this code does not grant rights to external data. Raw data and research artifacts remain
ignored by Git even after local setup.

Official sources:

- [NASA dataset catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
- [NASA PCoE repository, item 6](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

The PCoE page requests acknowledgment of the repository and data contributors.
Dataset citation: A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation
Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
Related paper: A. Saxena, K. Goebel, D. Simon and N. Eklund (2008), *Damage Propagation
Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM08, Denver, Colorado.

The existing local FD001 files' SHA256 hashes are recorded in data/cmapss/checksums.json.
These establish which inputs the optional workflow expects; they do not establish license
permissions or authenticate an arbitrary download. The local measurements' upstream chain
of custody before this project was reviewed has not been independently established.

After obtaining the official archive yourself:

```powershell
python scripts/import_cmapss.py --archive "C:\path\to\CMAPSSData.zip"
python -m svf.rul_model
$env:SVF_HEALTH_SOURCE = "cmapss"
python -m streamlit run app.py
```

The importer accepts the inner archive or NASA's nested item-6 archive. It extracts only
the three named FD001 files after all checksums pass. Training creates a local model and
manifest. To include optional model tests, set `SVF_TEST_CMAPSS=1` before running tests.
All reported NASA-mode errors use a RUL target capped at 125 simulated cycles, not flight cycles.
Synthetic mode is restored by setting `SVF_HEALTH_SOURCE=synthetic` or clearing the variable.

## Synthetic history and prediction research

The docs-and-predictions additions include a frozen synthetic history workbook, a
separately generated synthetic holdout workbook, and experiment reports. These were
created by this project's own simulator (svf/fiveyear.py and the associated scripts),
not supplied by an airline or extracted from NASA measurements. Sidecar hashes identify
the frozen inputs. These original synthetic fixtures/reports fall within the project's
original-material license; third-party packages keep their own licenses.

The 20-engine interactive planning fixture and the 80-engine research history are
separate demonstrations. Multiple seeds and the holdout still use the same simulator;
reported results are not evidence of accuracy on real operators or independent data.
The NASA exclusions and separate research setup above remain unchanged.

## Engine-support ownership and agreement examples

`svf/support.py` authors eight fictional pool engines, ownership/consent records, twenty
customer support contracts and a deliberately late scheduled lease return. `DEMO-CFG-A`
and `DEMO-CFG-B` are authored eligibility labels, not OEM interchangeability evidence.
Names, permissions, dates and obligations are illustrative and are not taken from legal
agreements or real customers. These original fixtures use the repository MIT license.
Local support edits and confirmed reservations live in ignored `var/engine_support.json`;
they are not included in the public practice pack or committed automatically.
