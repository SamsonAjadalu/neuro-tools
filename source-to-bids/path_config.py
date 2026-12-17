"""Parse root-relative source templates and direct BIDS scan rules."""

from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import PurePosixPath
import re


OPTIONAL_FIELDS = frozenset(("session", "run", "variant"))
INDEX_FIELDS = frozenset(("series", "run", "echo", "flip", "inv", "chunk"))
LABEL = re.compile(r"[a-zA-Z0-9]+")
FIELD = re.compile(r"\{([a-z][a-z0-9_]*)\}")
ENTITY_ORDER = (
    "task", "acq", "ce", "rec", "dir", "run", "mod", "echo",
    "flip", "inv", "mt", "part", "recording", "chunk",
)


class Unmatched(ValueError):
    """A source path or scan does not belong to this configuration."""


class Held(ValueError):
    """A candidate needs review before conversion."""


def label(value):
    return bool(LABEL.fullmatch(value))


def field_value(name, value):
    if name in INDEX_FIELDS:
        return bool(re.fullmatch(r"[0-9]+", value))
    if name in {"date", "timestamp"}:
        if not re.fullmatch(r"[0-9]{8}" if name == "date" else r"[0-9]{14}", value):
            return False
        try:
            datetime.strptime(value, "%Y%m%d" if name == "date" else "%Y%m%d%H%M%S")
        except ValueError:
            return False
        return True
    if name in {"subject", "session"}:
        return label(value)
    return bool(re.fullmatch(r"[a-zA-Z0-9+_.-]+", value))


def template_tokens(template):
    tokens = []
    end = 0
    for match in FIELD.finditer(template):
        if match.start() != end:
            tokens.append((False, template[end:match.start()]))
        tokens.append((True, match[1]))
        end = match.end()
    if end != len(template):
        tokens.append((False, template[end:]))
    if any("{" in value or "}" in value for is_field, value in tokens if not is_field):
        raise ValueError(f"invalid path template: {template}")
    return tokens


def match_component(tokens, value, captures):
    if not tokens:
        if not value:
            yield captures
        return
    (is_field, token), *remaining = tokens
    if not is_field or token in captures:
        literal = captures[token] if is_field else token
        if value.startswith(literal):
            yield from match_component(remaining, value[len(literal):], captures)
        return

    for end in range(1, len(value) + 1) if remaining else (len(value),):
        if remaining and not remaining[0][0] and not value.startswith(remaining[0][1], end):
            continue
        candidate = value[:end]
        if field_value(token, candidate):
            yield from match_component(remaining, value[end:], {**captures, token: candidate})


class PathTemplate:
    def __init__(self, template):
        parts = template.split("/")
        if any(part in {"", ".", ".."} for part in parts) or "\\" in template:
            raise ValueError("path_template must be a root-relative path")
        self.fields = {match[1] for match in FIELD.finditer(template)}
        self.components = [template_tokens(part) for part in parts]
        optional = sorted(self.fields & OPTIONAL_FIELDS)
        self.variants = []
        for count in range(len(optional) + 1):
            for absent in combinations(optional, count):
                self.variants.append([self.without(component, absent) for component in self.components])

    @staticmethod
    def without(component, absent):
        result = []
        for is_field, token in component:
            if is_field and token in absent:
                if result and not result[-1][0] and result[-1][1].endswith("_"):
                    literal = result.pop()[1][:-1]
                    if literal:
                        result.append((False, literal))
                continue
            result.append((is_field, token))
        return result

    def match(self, parts, known_scan=None):
        if len(parts) != len(self.components):
            raise Unmatched("path depth differs from path_template")

        def walk(components, remaining, captures):
            if not components:
                yield captures
                return
            for result in match_component(components[0], remaining[0], captures):
                yield from walk(components[1:], remaining[1:], result)

        matches = []
        recognized = []
        for components in self.variants:
            for candidate in walk(components, parts, {}):
                if known_scan is None or known_scan(candidate):
                    if recognized and candidate != recognized[0]:
                        raise Held("ambiguous path_template match")
                    recognized = [candidate]
                elif len(matches) < 2 and candidate not in matches:
                    matches.append(candidate)
        if recognized:
            return recognized[0]
        if len(matches) > 1:
            raise Held("ambiguous path_template match")
        if not matches:
            raise Unmatched("path or repeated fields differ from path_template")
        return matches[0]


@dataclass(frozen=True)
class ScanRule:
    folder: str
    suffix: str
    entities: dict
    sourcedata: bool

    @classmethod
    def parse(cls, value, fields):
        route, *options = map(str.strip, value.split(","))
        parts = route.split("/")
        sourcedata = len(parts) == 3 and parts.pop(0) == "sourcedata"
        if len(parts) != 2 or not all(map(label, parts)):
            raise ValueError(f"expected folder/suffix or sourcedata/folder/suffix: {route}")
        folder, suffix = parts
        entities = {}
        for option in options:
            key, sep, value = option.partition("=")
            key, value = key.strip(), value.strip()
            reference = FIELD.fullmatch(value)
            if not sep or not label(key) or key in {"sub", "ses"} or key in entities:
                raise ValueError(f"invalid or repeated entity: {option}")
            if (reference and reference[1] not in fields) or (not reference and not label(value)):
                raise ValueError(f"invalid entity value: {option}")
            entities[key] = value
        return cls(folder, suffix, entities, sourcedata)

    def resolved_entities(self, captures):
        result = {}
        for key, value in self.entities.items():
            reference = FIELD.fullmatch(value)
            if reference:
                value = captures.get(reference[1])
                if value is None and reference[1] in OPTIONAL_FIELDS:
                    continue
            if not value or not field_value(key, value):
                raise Held(f"invalid value for {key}")
            if key not in INDEX_FIELDS and not label(value):
                raise Held(f"invalid BIDS label for {key}")
            result[key] = str(int(value)) if key in INDEX_FIELDS else value
        return result

    def destination(self, identity, entities):
        keys = [key for key in ENTITY_ORDER if key in entities]
        keys.extend(key for key in entities if key not in ENTITY_ORDER)
        name = "_".join((*identity, *(f"{key}-{entities[key]}" for key in keys), self.suffix))
        prefix = ("sourcedata",) if self.sourcedata else ()
        return PurePosixPath(*prefix, *identity, self.folder, name + ".nii.gz")


class PathConfig:
    def __init__(self, config):
        dataset = config["dataset"]
        if "filename_template" in dataset:
            raise ValueError("choose one of path_template and filename_template")
        self.template = PathTemplate(dataset["path_template"])
        if not {"subject", "scan"} <= self.template.fields:
            raise ValueError("path_template requires subject and scan fields")
        self.session_default = dataset.get("session_default")
        self.sessions = self.fold(config["session_map"].items()) if "session_map" in config else {}
        if any(not label(value) for value in self.sessions.values()) or (
            self.session_default is not None and not label(self.session_default)
        ):
            raise ValueError("session labels must be alphanumeric")
        self.scans = self.fold((key, ScanRule.parse(value, self.template.fields))
                               for key, value in config["scans"].items())
        if not self.scans:
            raise ValueError("path_template requires at least one scan rule")
        self.copy = dict(config["copy"]) if "copy" in config else {}
        if any(key in {"", ".", ".."} or "/" in key or "\\" in key or not label(value)
               for key, value in self.copy.items()):
            raise ValueError("[copy] requires a directory name and an alphanumeric output folder")
        parts = dataset["path_template"].split("/")
        self.visit_depth = max((index for index, part in enumerate(parts[:-1], 1)
                                if set(FIELD.findall(part)) & {"subject", "session", "date"}), default=0)
        self.directory = None
        if self.copy:
            if not self.visit_depth:
                raise ValueError("[copy] requires a visit directory in path_template")
            self.directory = PathTemplate("/".join(parts[:self.visit_depth]))
            if "subject" not in self.directory.fields:
                raise ValueError("[copy] requires the visit directory to capture subject")

    @staticmethod
    def fold(items):
        result = {}
        for key, value in items:
            normalized = key.casefold()
            if normalized in result:
                raise ValueError(f"case-insensitive duplicate rule: {key}")
            result[normalized] = value
        return result

    def identity(self, captures):
        session = captures.get("session")
        if session and self.sessions:
            if session.casefold() not in self.sessions:
                raise Held(f"unknown session label: {session}")
            session = self.sessions[session.casefold()]
        session = session or self.session_default
        subject = f"sub-{captures['subject']}"
        return (subject, f"ses-{session}") if session else (subject,)

    def known_scan(self, captures):
        key = captures["scan"].casefold()
        variant = captures.get("variant", "").casefold()
        return key in self.scans or f"{key}/{variant}" in self.scans

    def rule(self, captures):
        key = captures["scan"].casefold()
        variant = captures.get("variant")
        if variant:
            variant_key = f"{key}/{variant.casefold()}"
            if variant_key in self.scans:
                return self.scans[variant_key]
            if any(rule.startswith(key + "/") for rule in self.scans):
                raise Held(f"unmapped scan variant: {variant_key}")
        if key not in self.scans:
            raise Unmatched(f"unmapped sequence: {captures['scan']}")
        return self.scans[key]
