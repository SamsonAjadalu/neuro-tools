# Source To BIDS

Convert configured MINC files, or organize existing NIfTI files, into a BIDS dataset.

## Installation

From the repository root, run `bash setup.sh`.

## Run

Use `compass_to_bids_config.txt` for COMPASS-ND. Use `source_to_bids_config.txt` as a template for another dataset.

`source_extension` accepts one extension or a comma-separated list, for example:

```ini
source_extension=.mnc,.nii,.nii.gz
```

The converter selects MINC or NIfTI separately for each file from its extension.

```bash
python source_to_bids.py INPUT_FOLDER \
  --config compass_to_bids_config.txt \
  --output BIDS_OUTPUT
```

The input may be one file or a folder. A normal run performs preflight checks before conversion and writes `conversion.log` and `conversion_manifest.tsv` in the output folder.

To check filenames, headers, dimensions, DWI metadata, and destination collisions without writing outputs:

```bash
python source_to_bids.py INPUT_FOLDER \
  --config compass_to_bids_config.txt \
  --output BIDS_OUTPUT \
  --dry-run
```

Use `--overwrite` only when replacing an existing complete output is intentional. A collision between two source files in the same batch always fails.

## Example 1

Use the folder containing the visit folders as the input root. Example 1
reads images directly inside each visit and copies the configured physiology
folder. Numbered series folders stay outside the conversion.

```bash
python source_to_bids.py /path/to/input \
  --config example_1_config.txt \
  --output /path/to/bids \
  --dry-run
```

A `path_template` matches paths relative to the input root. Repeated fields
must agree, and optional `session`, `run`, and `variant` fields can omit
their preceding underscore. The session map translates the source label, and
`session_default` supplies a label for visits that omit one.

Scan rows select an output as `folder/suffix`; a rule such as
`sequence/variant` selects a filename variant. Use
`sourcedata/folder/suffix` for named source images, and `[copy]` to
preserve a directory tree under the matching subject and session.

The preview reports ready, held, and unmatched inputs and shows metadata
warnings. The converter copies matching JSON, gradient, and ASL context
sidecars as supplied. Missing JSON is reported without creating a substitute,
and JSON values such as `IntendedFor` are preserved as written. Each mapped
image and its sidecars are written independently. Raw NIfTI DWI requires
a matching gradient pair with valid dimensions and values.

Destination and visit collisions block the batch. Run without `--dry-run`
to write the outputs, log, and manifest. Reruns use source file sizes and
modification times to identify prior outputs. For outputs from an earlier
path-template version, use a fresh output directory or explicitly replace
a complete output from the same source with `--overwrite`.

Run the [official BIDS Validator](https://bids-validator.readthedocs.io/) on
the resulting dataset for comprehensive checks. The validator can also
identify metadata references that need updating after files are renamed.
