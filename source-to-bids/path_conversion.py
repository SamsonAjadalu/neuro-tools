"""Preview and write the image bundles selected by a path-template config."""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory

from path_config import Held, PathConfig, Unmatched


@dataclass
class Plan:
    source: Path
    status: str = "ready"
    reason: str = ""
    identity: tuple = ()
    warnings: list = field(default_factory=list)
    destination: PurePosixPath | None = None
    files: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    source_state: str = ""
    source_format: str = ""
    copy_tree: bool = False

    def hold(self, reason):
        self.status, self.reason = "held", reason


def source_stem(path):
    return path.with_name(path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem)


def output_stem(path):
    return path.with_name(path.name.removesuffix(".nii.gz"))


def companion_paths(stem):
    return {extension: stem.with_name(stem.name + extension) for extension in (".json", ".bval", ".bvec")}


def context_path(stem):
    return stem.with_name(stem.name.removesuffix("_asl") + "_aslcontext.tsv")


def validate_gradients(bval, bvec, shape):
    import numpy as np

    if bval is None or bvec is None:
        raise Held("missing gradient pair")
    values = np.loadtxt(bval, ndmin=2)
    vectors = np.loadtxt(bvec, ndmin=2)
    if len(shape) not in (3, 4):
        raise Held("DWI requires a 3D or 4D image")
    volumes = shape[3] if len(shape) == 4 else 1
    if (values.shape != (1, volumes) or vectors.shape != (3, volumes)
            or not np.isfinite(values).all() or not np.isfinite(vectors).all() or (values < 0).any()):
        raise Held("gradient shape or values do not agree with the image")
    norm = np.linalg.norm(vectors, axis=0)
    unit = np.isclose(norm, 1, atol=1e-3)
    zero = np.isclose(norm, 0, atol=1e-6)
    if not np.all(unit | (zero & (values[0] <= 50))):
        raise Held("invalid gradient vector norms")


def collect_sidecars(plan, stem, base, rule, entities, embedded_metadata):
    sidecars = {key: path for key, path in companion_paths(stem).items() if path.is_file()}
    for extension, source in sidecars.items():
        plan.files[base.with_name(base.name + extension)] = source

    metadata = embedded_metadata
    if sidecars.get(".json"):
        try:
            metadata = json.loads(sidecars[".json"].read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as error:
            plan.warnings.append(f"source JSON could not be interpreted: {error}")
            metadata = None
    elif embedded_metadata:
        plan.metadata = embedded_metadata
        plan.files[base.with_name(base.name + ".json")] = None
    else:
        plan.warnings.append("source JSON sidecar is missing")

    if metadata is not None:
        for entity, field in (("dir", "PhaseEncodingDirection"), ("task", "TaskName")):
            if entity in entities and not metadata.get(field):
                plan.warnings.append(f"metadata is missing {field}")

    context_suffix = "_aslcontext.tsv"
    contexts = [stem.with_name(stem.name + context_suffix)]
    if stem.name.endswith("_asl"):
        contexts.append(context_path(stem))
    contexts = [context for context in contexts if context.is_file()]
    if contexts:
        destination = context_path(base)
        plan.files[destination] = contexts[0]
        if len(contexts) > 1:
            plan.warnings.append(f"multiple context sidecars; using {contexts[0].name}")
    elif rule.suffix == "asl" and not rule.sourcedata:
        plan.warnings.append("source ASL context sidecar is missing")

    return sidecars


def inspect_image(plan, rule, entities, extension, read_header):
    plan.source_format = "minc" if extension == ".mnc" else "nifti"
    image, metadata, _, _ = read_header(plan.source, plan.source_format, read_metadata=False)
    plan.files[plan.destination] = plan.source
    sidecars = collect_sidecars(plan, source_stem(plan.source), output_stem(plan.destination),
                               rule, entities, metadata)
    if not rule.sourcedata and rule.folder == "dwi" and rule.suffix == "dwi":
        if plan.source_format == "minc":
            raise Held("raw DWI in path-template mode requires a NIfTI input")
        validate_gradients(sidecars.get(".bval"), sidecars.get(".bvec"), image.shape)


def search_inputs(root, input_path, output, extensions, config):
    if input_path.is_file():
        if input_path.name.lower().endswith(extensions):
            yield input_path, False
        return
    image_depth = len(config.template.components) - 1
    for location, directories, files in os.walk(root):
        parent = Path(location)
        depth = len(parent.relative_to(root).parts)
        candidates = sorted(name for name in directories
                            if not (parent / name).is_symlink() and parent / name != output)
        directories.clear()
        for name in candidates:
            if depth == config.visit_depth and name in config.copy:
                yield parent / name, True
            elif depth < image_depth:
                directories.append(name)
        if depth == image_depth:
            for name in sorted(files):
                source = parent / name
                if not source.is_symlink() and name.lower().endswith(extensions):
                    yield source, False


def preflight(config, root, input_path, output, extensions, read_header):
    plans, visits = [], defaultdict(set)
    for source, copy_tree in search_inputs(root, input_path, output, extensions, config):
        plan = Plan(source, copy_tree=copy_tree)
        plans.append(plan)
        relative = source.relative_to(root)
        try:
            if copy_tree:
                captures = config.directory.match(relative.parts[:-1])
                plan.identity = config.identity(captures)
                plan.destination = PurePosixPath("sourcedata", *plan.identity, config.copy[source.name])
                if output.is_relative_to(source):
                    raise Held("output is inside the source copy directory")
                if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in source.rglob("*")):
                    raise Held("source copy requires regular files and directories")
                plan.files = {plan.destination: source}
            else:
                extension = next(ext for ext in extensions if source.name.lower().endswith(ext))
                captures = config.template.match(
                    (*relative.parts[:-1], source.name[:-len(extension)]), config.known_scan
                )
                plan.identity = config.identity(captures)
                rule = config.rule(captures)
                entities = rule.resolved_entities(captures)
                plan.destination = rule.destination(plan.identity, entities)
                inspect_image(plan, rule, entities, extension, read_header)
            plan.source_state = source_state(plan)
        except Unmatched as error:
            plan.status, plan.reason = "unmatched", str(error)
        except (ValueError, OSError) as error:
            plan.hold(str(error))
        if plan.identity:
            visits[plan.identity].add(PurePosixPath(*relative.parts[:config.visit_depth]))

    conflicts = [f"visit collision for {'/'.join(identity)}: {', '.join(map(str, sorted(paths)))}"
                 for identity, paths in visits.items() if len(paths) > 1]
    return plans, conflicts


def destination_conflicts(output, plans, reports):
    owners = {}
    spelling = {}
    existing_names = {}
    conflicts = []
    claimed = [(output / path, plan) for plan in plans if plan.status == "ready" for path in plan.files]
    for path, plan in claimed + [(path, None) for path in reports]:
        key = tuple(part.casefold() for part in path.parts)
        if key in owners:
            conflicts.append(f"destination collision: {path}")
        owners[key] = plan
        if path.is_relative_to(output):
            for item in (path, *(parent for parent in path.parents if parent.is_relative_to(output))):
                item_key = tuple(part.casefold() for part in item.parts)
                previous = spelling.setdefault(item_key, item)
                if previous != item:
                    conflicts.append(f"case collision: {previous} and {item}")
                if item.parent.is_dir():
                    if item.parent not in existing_names:
                        existing_names[item.parent] = {entry.name for entry in item.parent.iterdir()}
                    names = existing_names[item.parent]
                    if any(name.casefold() == item.name.casefold() and name != item.name for name in names):
                        conflicts.append(f"case collision with existing output: {item}")
            if path.name.endswith(".nii.gz") and path.with_suffix("").exists():
                conflicts.append(f"uncompressed image already exists: {path.with_suffix('')}")
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
            conflicts.append(f"destination uses a symbolic link: {path}")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            conflicts.append(f"destination parent is not a directory: {path}")
    for key in owners:
        if any(key[:length] in owners for length in range(1, len(key))):
            conflicts.append(f"overlapping destinations: {Path(*key)}")
    return conflicts


def source_state(plan):
    paths = list(plan.source.rglob("*")) if plan.copy_tree else [
        source for source in plan.files.values() if source is not None
    ]
    entries = []
    for path in sorted(paths):
        stat = path.stat()
        entries.append((path.relative_to(plan.source.parent).as_posix(), stat.st_size, stat.st_mtime_ns))
    return json.dumps(entries, separators=(",", ":"))


def existing_conflicts(output, plans, manifest, overwrite):
    previous = {}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row.get("status") in {"converted", "copied", "skipped"}:
                    previous[row.get("output_file")] = row
    conflicts = []
    for plan in plans:
        if plan.status not in {"ready", "skipped"}:
            continue
        plan.status = "ready"
        paths = [output / relative for relative in plan.files]
        if not plan.copy_tree:
            stem = output_stem(plan.destination)
            companions = set(companion_paths(stem).values())
            if stem.name.endswith("_asl"):
                companions.add(context_path(stem))
            for relative in sorted(companions - plan.files.keys()):
                existing = output / relative
                if existing.exists() or existing.is_symlink():
                    conflicts.append(f"existing sidecar has no mapped source: {existing}")
        present = [path for path in paths if path.exists()]
        if not present:
            continue
        correct_type = Path.is_dir if plan.copy_tree else Path.is_file
        row = previous.get(str(output / plan.destination), {})
        if len(present) != len(paths) or not all(correct_type(path) for path in paths):
            conflicts.append(f"incomplete or conflicting output: {output / plan.destination}")
        elif row.get("source_file") != str(plan.source):
            conflicts.append(f"existing output has no matching source provenance: {output / plan.destination}")
        elif not overwrite:
            if plan.copy_tree and not all((paths[0] / path.relative_to(plan.source)).is_file()
                                          if path.is_file() else (paths[0] / path.relative_to(plan.source)).is_dir()
                                          for path in plan.source.rglob("*")):
                conflicts.append(f"incomplete directory copy: {paths[0]}")
            elif row.get("source_state") == plan.source_state:
                plan.status = "skipped"
            elif not row.get("source_state"):
                conflicts.append(f"existing output predates source state tracking; use --overwrite: {output / plan.destination}")
            else:
                conflicts.append(f"source changed for existing output: {output / plan.destination}")
    return conflicts


def write_bundle(plan, output, write_image):
    with TemporaryDirectory(prefix=".bundle-", dir=output) as temporary:
        stage = Path(temporary)
        replacements = []
        for index, (relative, source) in enumerate(plan.files.items()):
            destination = output / relative
            staged = stage / f"{index}-{destination.name}"
            if plan.copy_tree:
                shutil.copytree(source, staged)
            elif source is None:
                staged.write_text(json.dumps(plan.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            elif relative == plan.destination:
                write_image(source, staged, plan.source_format, lossless_nifti=True)
            else:
                shutil.copy2(source, staged)
            replacements.append((staged, destination, stage / f"backup-{index}"))

        if source_state(plan) != plan.source_state:
            raise ValueError("source changed after preflight")
        published, backups = [], []
        try:
            for staged, destination, backup in replacements:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    os.replace(destination, backup)
                    backups.append((backup, destination))
                os.replace(staged, destination)
                published.append((destination, staged))
        except BaseException:
            for destination, staged in reversed(published):
                os.replace(destination, staged)
            for backup, destination in reversed(backups):
                os.replace(backup, destination)
            raise


def write_manifest(path, output, plans):
    path.parent.mkdir(parents=True, exist_ok=True)
    retained = []
    if path.is_file():
        written = {str(output / plan.destination) for plan in plans
                   if plan.status in {"converted", "copied", "skipped"}}
        with path.open(newline="", encoding="utf-8") as stream:
            retained = [row for row in csv.DictReader(stream, delimiter="\t")
                        if row.get("status") in {"converted", "copied", "skipped"}
                        and row.get("output_file") not in written]
    fields = ("source_file", "status", "output_file", "reason", "warnings", "source_state")
    with TemporaryDirectory(prefix=".manifest-", dir=path.parent) as staging:
        staged = Path(staging) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(fields)
            for row in retained:
                writer.writerow(row.get(name, "") for name in fields)
            for plan in plans:
                writer.writerow((plan.source, plan.status, output / plan.destination if plan.destination else "",
                                 plan.reason, " | ".join(plan.warnings), plan.source_state))
        os.replace(staged, path)


def write_outputs(plans, output, write_image):
    for plan in plans:
        if plan.status != "ready":
            continue
        try:
            write_bundle(plan, output, write_image)
            plan.status = "copied" if plan.copy_tree else "converted"
        except (OSError, ValueError) as error:
            plan.status, plan.reason = "failed", str(error)


def report_lines(plan, output):
    destination = f" -> {output / plan.destination}" if plan.destination else ""
    reason = f" ({plan.reason})" if plan.reason else ""
    yield f"{plan.status}: {plan.source}{destination}{reason}"
    for warning in plan.warnings:
        yield f"warning: {plan.source}: {warning}"


def run_path_conversion(args, input_path, output, parser, extensions, read_header, write_image, description, ignore):
    config = PathConfig(parser)
    root = input_path if input_path.is_dir() else input_path.parent
    if output == root or root.is_relative_to(output):
        raise ValueError("output must be outside or below the input root")
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else output / "conversion_manifest.tsv"
    log = Path(args.log).expanduser().resolve() if args.log else output / "conversion.log"
    reports = [manifest, log, output / "dataset_description.json", output / ".bidsignore", output / ".conversion.lock"]
    plans, conflicts = preflight(config, root, input_path, output, tuple(extensions), read_header)
    if not plans:
        raise ValueError("no source images or copy folders found")
    for report in reports:
        if report.is_relative_to(root) and not report.is_relative_to(output):
            conflicts.append(f"report path is inside the input tree: {report}")
        if report.exists() and not report.is_file():
            conflicts.append(f"report path is not a file: {report}")
    conflicts += destination_conflicts(output, plans, reports)
    conflicts += existing_conflicts(output, plans, manifest, args.overwrite)
    dataset_description = output / "dataset_description.json"
    if dataset_description.is_file():
        existing_description = json.loads(dataset_description.read_text(encoding="utf-8"))
        if not isinstance(existing_description, dict) or existing_description.get("Name") != parser["dataset"].get(
            "name", "Converted imaging dataset"
        ):
            conflicts.append(f"existing dataset has a different name: {dataset_description}")
    for plan in plans:
        for line in report_lines(plan, output):
            print(line)
    if conflicts:
        for conflict in dict.fromkeys(conflicts):
            print(f"conflict: {conflict}")
        return 1
    if args.dry_run:
        return 0

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        conflicts = destination_conflicts(output, plans, reports)
        conflicts += existing_conflicts(output, plans, manifest, args.overwrite)
        if conflicts:
            raise ValueError("; ".join(conflicts))
        if not dataset_description.exists():
            description(output, parser)
        if not (output / ".bidsignore").exists():
            ignore(output)
        write_outputs(plans, output, write_image)
        write_manifest(manifest, output, plans)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(f"{line}\n" for plan in plans for line in report_lines(plan, output)),
                       encoding="utf-8")
        return int(any(plan.status == "failed" for plan in plans))
