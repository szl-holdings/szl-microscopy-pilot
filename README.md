# Microscopy image QC pilot

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

A small, CPU-only example of how to attach a checkable explanation to an image-quality measurement. It reads two images, verifies their recorded byte hashes, measures a few simple pixel properties, and writes a JSON report with evidence, caveats, and a pending human decision. The example uses a matched field from [BBBC006v1](https://bbbc.broadinstitute.org/BBBC006), an openly released U2OS microscopy image set. This is a worked quality-control example, not a benchmark result or a biological finding.

## Scope and data boundary

The repository provides a CPU-only BBBC006 quality-control example, offline HistoForge intake, and study-to-training planning. The pathology frontier workflow uses no patient data. No real histology images or weights are bundled or downloaded. HistoForge intake writes a private, non-executable evidence record and does not authorize private dataset upload.

## HistoForge histology → guarded training intake (no compute)

SZL now has an **offline, source-pinned HistoForge ingestion contract**
alongside the existing BBBC006 microscopy QC pilot. It reads HistoForge
schema-v2 `dataset.json` directly from a bounded ZIP plus its
dataset-digest-bound split sidecar, verifies every declared archive member's
SHA-256 without extracting or executing model code, checks image/ROI
and specimen group partition invariants, and writes a private
**non-executable** intake evidence record.

The entry point is `python -m microscopy_pilot histoforge-admit --request
/path/to/intake.json --out /path/to/evidence.json`. It uses
`rfc8785==0.1.4` to reproduce HistoForge's native canonical scientific
dataset digest. The standalone `python -m microscopy_pilot.histoforge_intake`
form has the same semantics. The request is a separate, SZL-reviewed
declaration of exact source revisions, local archive/sidecar SHA-256 and
**untrusted** permission fields.

**No real histology images or weights are bundled or downloaded.** No
HistoForge/Modal execution, new GPU job, billable activity, private dataset
upload, model evaluation, publication or clinical claim is authorized by
this integration. HistoForge's QuPath extension is GPL-3.0; backend/model
implementation software is Apache-2.0 (+ Cellpose BSD notices); actual
Hugging Face starter weights may be gated with different terms. Preserve
upstream model and dataset rights before training.

See [the exact source contract, reproducible setup and remaining scientific
admission gates](docs/HISTOFORGE_TRAINING_INTAKE.md).

## Pathology frontier research and original evaluation mathematics

The [HistoForge intake](docs/HISTOFORGE_TRAINING_INTAKE.md) is now
paired with a source-pinned [comparative research curriculum](docs/PATHOLOGY_FRONTIER_RESEARCH.md):
15 major pathology/segmentation codebases and publications, nine
non-executing experiment arms, and an original bounded Python reference
for panoptic quality, foreground Dice and specimen-level uncertainty.
This is **study-to-training planning only**—no weights downloaded, no
paid GPU jobs, no patient data, and no completed external benchmark.

```sh
uv run --frozen python -m microscopy_pilot.pathology_frontier \
  --registry research/pathology_frontier_v1.json \
  --out /private/pathology-study-plan.json
```

The command compiles research hypotheses and required rights, physical
scale, patient-held-out and source-evidence gates; **it does not create a
trainable GPU job**. The original [registry](research/pathology_frontier_v1.json)
pins all external source commits and retains software/weight licensing
warnings, including restricted CellViT++ code, Cellpose pretrained models
and gated pathology encoders.

## Five-minute quickstart

From the repository root, with [uv](https://docs.astral.sh/uv/) available:

```sh
uv --cache-dir .uv-cache run --locked python -m microscopy_pilot run --manifest examples/bbbc006v1/manifest.json --out report.json
```

The command verifies the local source files before measurement and writes `report.json`. It uses Python 3.11 or newer and Pillow 13.0.0. To check the source files without producing a report:

```sh
uv --cache-dir .uv-cache run --locked python -m microscopy_pilot verify --manifest examples/bbbc006v1/manifest.json
```

Without uv, install the package and its exact Pillow pin into a virtual environment, then run the same module from the repository root:

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install -e '.[test]'
python -m microscopy_pilot verify --manifest examples/bbbc006v1/manifest.json
```

The `test` extra adds no packages; the suite uses the standard-library `unittest`. A pip install resolves `Pillow==13.0.0` from PyPI without the hashes recorded in `uv.lock`.

See the [five-minute walkthrough](docs/WORKED_EXAMPLE.md) and its [readable report](docs/worked_report.html). The machine-readable output follows [the explanation schema](schemas/explanation.schema.json). The command runs locally; it does not call an atlas or model API.

## What the report says

The report keeps each kind of evidence visible:

| Field | Meaning |
| --- | --- |
| `dataset` and `images` | Accession, source page, citation, source URLs, byte counts, SHA-256 hashes, and measured image properties. |
| `method` | The exact algorithm version, parameters, and known limits. |
| `comparison` | Whether the two images can be compared and, if so, which has the larger measured focus proxy. |
| `explanation` | A bounded image-quality claim, supporting metric pointers, counter-evidence, and uncertainty. |
| `human_decision` | `pending`. A researcher can decide `keep`, `exclude`, `reacquire`, or `uncertain` after reviewing the images and experiment context. |
| `biological_assessment` | `abstain`. Image-quality measurements do not establish phenotype, diagnosis, cell identity, or assay effect. |
| `atlas` and `specialist_model` | `not_configured`, with empty evidence. No atlas match or specialist-model result is implied. |

The calculation converts pixel values to a grayscale intensity in `[0, 1]`. It records dimensions, mean intensity, fractions within one code value of the encoded dark and bright endpoints, and a four-neighbor Laplacian variance. The comparison uses a dimensionless `focus_proxy`: mean squared interior four-neighbor Laplacian divided by squared mean intensity. Higher values indicate more high-frequency image structure under this definition. They do not by themselves prove that an image is in focus. The near-endpoint fractions describe encoded pixels; for 16-bit TIFF they do **not** establish detector saturation without the acquisition range.

Comparisons require the same recorded field, channel, and dimensions. Recorded exposure, gain, or processing settings must agree when provided for both images. Unrecorded settings are called out as uncertainty. Flat texture, mismatched fields or channels, gain or normalization changes, and deterministic image noise can confound a focus proxy. The report offers a measurement and a reasoned review aid, never an automatic exclusion.

## Example provenance and use

The worked images come from [BBBC006, version 1](https://bbbc.broadinstitute.org/BBBC006). The source describes a z-stack of U2OS cells, with z = 16 at the optimal focal plane and z = 11–23 classified in focus by an expert. Our manifest records the chosen files, their archive URLs, local byte counts, hashes, and field metadata. The raw 16-bit TIFFs are a single matched field, not the entire data set. The example does not train a model, segment cells, or validate a general-purpose focus classifier.

Please cite the source as recommended by the collection: “We used the image set BBBC006v1 from the Broad Bioimage Benchmark Collection [Ljosa et al., *Nature Methods*, 2012, [doi:10.1038/nmeth.2083](https://doi.org/10.1038/nmeth.2083)].” The [BBBC006 page](https://bbbc.broadinstitute.org/BBBC006) links the images and records Anne Carpenter's copyright waiver for the U2OS images and ground truth under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The original code and documentation in this repository are under [MIT](LICENSE). The dataset's CC0 status and scientific citation are separate from this repository's software license; neither implies endorsement by Broad or the image contributors.

## Reproduce or adapt the example

`examples/bbbc006v1/manifest.json` is the input record. Preserve its source and license fields, exact byte counts, and SHA-256 hashes when sharing a report. A changed or damaged file must fail verification rather than silently producing new measurements. The run verifies local bytes; source URLs and acquisition metadata are recorded from the manifest and are not independently checked against the remote archive on each run. The report contains the method version, decoder, and parameters so a later run can be compared with the same algorithm. For another sample, provide verified metadata and permission, then use the same schema to keep observations separate from biological interpretation.

The checked-in [example report](examples/bbbc006v1/report.json) is the reference output. It retains its original Pillow 11.3.0 decoder provenance. The Pillow 13.0.0 compatibility test verifies identical image measurements and report fields except for the newly reported decoder version; it does not rewrite that historical report. The HTML builder applies the same rule: it stops unless a fresh verified run reproduces every field of that report except `method.parameters.decoder`. To regenerate the static HTML view from that report and the original TIFFs:

```sh
uv --cache-dir .uv-cache run --locked python -m tools.build_worked_report
```

Add `--check` to rebuild the page in memory without writing it; the command exits 1 if `docs/worked_report.html` is stale. With the locked toolchain on Linux x86-64, the rebuild is byte-identical to the committed page. If a different zlib build changes only the PNG compression bytes, `--check` compares the decoded preview pixels instead and says so.

The HTML embeds small display-only PNG previews made with one shared linear scale; the code measures the original TIFF bytes.

To fetch the two TIFFs from the Broad archives instead of using the committed copies, run `python tools/fetch_native_example.py` (network required). It requests only each file's recorded byte range, refuses redirects, and rejects a response whose status, range, length, decompressed size, CRC-32, or SHA-256 differs from the record. Both files are verified before either is written to `examples/bbbc006v1/images/` (or `--output-dir`).

The tests include missing metadata, damaged bytes or hash mismatch, unsupported biological claims, absent atlas evidence, the quickstart commands, and the HTML rebuild. Run them from the repository root with:

```sh
uv --cache-dir .uv-cache run --locked python -m unittest discover -s tests
```

After the pip install above, `python -m unittest discover -s tests` runs the same suite.

No patient data, paid model service, credential, or Docker environment is required.

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org. This repository publishes none of them; its example images, manifest, and reports live here.



## What this is NOT

- The BBBC006 example is not a benchmark result or a biological finding.
- The QC report leaves the human decision pending.
- The HistoForge integration does not authorize HistoForge/Modal execution, a new GPU job, billable activity, model evaluation, publication, or a clinical claim.
- The pathology frontier command does not create a trainable GPU job.
- The pathology frontier workflow downloads no weights, runs no paid GPU jobs, and has no completed external benchmark.
