"""Registry of prompt templates with versions and deployment labels."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
import sys
from datetime import datetime, timezone

if sys.version_info >= (3, 11):
    from datetime import UTC
else:
    UTC = timezone.utc
from string import Formatter
from threading import RLock
from typing import Any

from .compression_presets import list_presets
from .prompt_cache_audit import audit_prompt_cacheability
from .prompt_cache_stability_guard import cache_align_sections, evaluate_prompt_stability
from .bounded_registry import BoundedDict
from .account_registry import AccountMapping, full_scope, has_own_store, shared_store
from .constants import MAX_PROMPT_TEMPLATES

# "{name}", or "{{name}}" for a literal "{name}"
_PLACEHOLDER_RE = re.compile(r"\{\{([^\W\d]\w*)\}\}|\{([^\W\d]\w*)\}")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _normalize_variables(variables: list[str] | None) -> tuple[str, ...]:
    if not variables:
        return ()

    normalized: list[str] = []
    seen: set[str] = set()
    for variable in variables:
        candidate = str(variable).strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        normalized.append(candidate)
    return tuple(normalized)


def _has_wide_format(template: str, variables: dict[str, Any]) -> bool:
    """Return whether the format of a placeholder, as in "{price:.2f}", allows a very long text."""
    try:
        fields = list(Formatter().parse(template))
    except ValueError:  # The template contains other braces, so str.format is not used.
        return False
    return any(
        re.split(r"[.\[]", name, maxsplit=1)[0] in variables and re.search(r"\d{4}|\{", spec or "")
        for _, name, spec, _ in fields
        if name
    )


def _fill_placeholders(template: str, variables: dict[str, Any]) -> str:
    """Return the template with the values of its ``{name}`` placeholders.

    A template with double braces for literal text is filled by ``str.format``. If it is not valid
    for ``str.format``, for example because it contains JSON, its other braces stay as they are.

    Raises:
        ValueError: If a placeholder has no value, or a format that allows more than 999 characters
    """
    if _has_wide_format(template, variables):
        raise ValueError(
            "The format of a placeholder must not contain another placeholder or a number above 999"
        )
    try:
        return template.format(**variables)
    except (AttributeError, LookupError, TypeError, ValueError):
        names = {match[2] for match in _PLACEHOLDER_RE.finditer(template) if match[2]}
    missing = sorted(names - variables.keys())
    if missing:
        raise ValueError(
            f"The user prompt has placeholders without a value: {', '.join(missing)}. "
            "Pass the values in 'variables', or write {{name}} for the literal text {name}."
        )
    return _PLACEHOLDER_RE.sub(
        lambda match: f"{{{match[1]}}}" if match[1] else str(variables[match[2]]), template
    )


def _stable_prefix_text(version: PromptVersion) -> str:
    return f"[system_instructions]\n{version.system_prompt}"


def _stable_prefix_hash(version: PromptVersion) -> str:
    return hashlib.sha256(_stable_prefix_text(version).encode("utf-8")).hexdigest()


def _initial_stable_prefix_analysis(version: PromptVersion) -> dict[str, Any]:
    prefix_hash = _stable_prefix_hash(version)
    return {
        "stable_sections": ["system_instructions"],
        "version_a_hash": None,
        "version_b_hash": prefix_hash,
        "stable_prefix_changed": True,
        "stable_fields_changed": ["system_prompt"],
        "volatile_fields_changed": ["user_prompt_template", "variables", "metadata"],
        "impact": "initial_prefix_created",
    }


@dataclass(frozen=True)
class PromptVersion:
    """One version of a prompt template. It does not change after it is created."""

    version: int
    system_prompt: str
    user_prompt_template: str
    variables: tuple[str, ...]
    created_at: str
    change_note: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    source_preset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "system_prompt": self.system_prompt,
            "user_prompt_template": self.user_prompt_template,
            "variables": list(self.variables),
            "created_at": self.created_at,
            "change_note": self.change_note,
            "metadata": deepcopy(self.metadata),
            "source_preset": self.source_preset,
        }


@dataclass
class PromptTemplateRecord:
    """Prompt template with its versions and deployment labels."""

    name: str
    description: str
    created_at: str
    updated_at: str
    versions: dict[int, PromptVersion]
    deployment_labels: dict[str, int] = field(default_factory=dict)

    def latest_version(self) -> PromptVersion:
        return self.versions[max(self.versions)]

    def labels_for_version(self, version: int) -> list[str]:
        return sorted(
            label
            for label, deployed_version in self.deployment_labels.items()
            if deployed_version == version
        )

    def to_dict(self, include_versions: bool = False) -> dict[str, Any]:
        latest = self.latest_version()
        payload = {
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "latest_version": latest.version,
            "version_count": len(self.versions),
            "deployment_labels": dict(sorted(self.deployment_labels.items())),
            "latest_variables": list(latest.variables),
            "source_preset": latest.source_preset,
        }
        if include_versions:
            payload["versions"] = [self.versions[key].to_dict() for key in sorted(self.versions)]
        return payload


class PromptRegistry:
    """Prompt templates of each account, kept in memory.

    The registry contains one template for each compression preset. An account that changes such a
    template gets its own copy.
    """

    _instance: PromptRegistry | None = None

    def __init__(self, seed_defaults: bool = True, max_templates: int = MAX_PROMPT_TEMPLATES):
        if max_templates < 1:
            raise ValueError("max_templates must be >= 1")
        self._lock = RLock()
        self._templates = AccountMapping(lambda: BoundedDict(max_templates), scope=full_scope)
        self._defaults = {}
        if seed_defaults:
            with shared_store():
                self._seed_from_presets()
                self._defaults = deepcopy(dict(self._templates))

    @classmethod
    def get_registry(cls) -> PromptRegistry:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_singleton(cls) -> None:
        cls._instance = None

    def _seed_from_presets(self) -> None:
        for preset in list_presets():
            seed = preset.to_prompt_seed()
            if seed["name"] in self._templates:
                continue
            self.create_template(
                name=seed["name"],
                description=seed["description"],
                system_prompt=seed["system_prompt"],
                user_prompt_template=seed["user_prompt_template"],
                variables=seed["variables"],
                metadata=seed["metadata"],
                source_preset=seed["source_preset"],
                deployment_label=seed["deployment_label"],
            )

    def create_template(
        self,
        *,
        name: str,
        description: str,
        system_prompt: str,
        user_prompt_template: str,
        variables: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source_preset: str | None = None,
        deployment_label: str | None = None,
    ) -> PromptTemplateRecord:
        with self._lock:
            if name in self._templates or (has_own_store() and name in self._defaults):
                raise ValueError(f"Prompt template '{name}' already exists")

            timestamp = _utc_now()
            version = PromptVersion(
                version=1,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                variables=_normalize_variables(variables),
                created_at=timestamp,
                metadata=deepcopy(metadata or {}),
                source_preset=source_preset,
            )
            record = PromptTemplateRecord(
                name=name,
                description=description,
                created_at=timestamp,
                updated_at=timestamp,
                versions={1: version},
                deployment_labels={deployment_label: 1} if deployment_label else {},
            )
            self._templates[name] = record
            return record

    def update_template(
        self,
        name: str,
        *,
        description: str | None = None,
        system_prompt: str | None = None,
        user_prompt_template: str | None = None,
        variables: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        change_note: str = "",
    ) -> PromptVersion:
        with self._lock:
            record = self._require_template(name, writable=False)
            if all(
                value is None
                for value in (description, system_prompt, user_prompt_template, variables, metadata)
            ):
                raise ValueError(
                    "Specify at least one of 'description', 'system_prompt', 'user_prompt_template', "
                    "'variables' and 'metadata' to update a prompt template"
                )
            latest = record.latest_version()

            merged_metadata = deepcopy(latest.metadata)
            if metadata is not None:
                merged_metadata.update(metadata)

            new_version_number = latest.version + 1
            new_version = PromptVersion(
                version=new_version_number,
                system_prompt=system_prompt if system_prompt is not None else latest.system_prompt,
                user_prompt_template=(
                    user_prompt_template
                    if user_prompt_template is not None
                    else latest.user_prompt_template
                ),
                variables=(
                    _normalize_variables(variables) if variables is not None else latest.variables
                ),
                created_at=_utc_now(),
                change_note=change_note,
                metadata=merged_metadata,
                source_preset=latest.source_preset,
            )

            # The template of a preset is copied only after the new version was created without an
            # error.
            record = self._require_template(name, writable=True)
            record.versions[new_version_number] = new_version
            if description is not None:
                record.description = description
            record.updated_at = new_version.created_at
            return new_version

    def list_templates(self, include_versions: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._require_template(name).to_dict(include_versions=include_versions)
                for name in sorted(
                    set(self._templates) | (set(self._defaults) if has_own_store() else set())
                )
            ]

    def get_template(
        self,
        name: str,
        *,
        version: int | None = None,
        deployment_label: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name)
            resolved = self._resolve_version(
                record, version=version, deployment_label=deployment_label
            )
            return {
                "template": record.to_dict(include_versions=False),
                "resolved_version": resolved.to_dict(),
                "resolved_labels": record.labels_for_version(resolved.version),
            }

    def deploy_version(
        self,
        name: str,
        version: int,
        label: str,
        *,
        allow_stable_prefix_change: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name, writable=False)
            if version not in record.versions:
                raise ValueError(f"Version {version} does not exist for prompt template '{name}'")
            previous_version = record.deployment_labels.get(label)
            stable_prefix_analysis = (
                self._build_stable_prefix_analysis(
                    record.versions[previous_version],
                    record.versions[version],
                )
                if previous_version is not None
                else None
            )
            if (
                previous_version is not None
                and stable_prefix_analysis is not None
                and stable_prefix_analysis["stable_prefix_changed"]
                and not allow_stable_prefix_change
            ):
                raise ValueError(
                    "Deploying this version would change the stable prompt prefix of the label "
                    f"'{label}', so providers could not reuse the cached prefix. "
                    "Set allow_stable_prefix_change=True to deploy it anyway."
                )
            record = self._require_template(name, writable=True)
            record.deployment_labels[label] = version
            record.updated_at = _utc_now()
            return {
                "name": name,
                "label": label,
                "version": version,
                "previous_version": previous_version,
                "stable_prefix_analysis": stable_prefix_analysis,
                "allow_stable_prefix_change": allow_stable_prefix_change,
                "deployment_labels": dict(sorted(record.deployment_labels.items())),
            }

    def compare_versions(self, name: str, version_a: int, version_b: int) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name)
            if version_a not in record.versions or version_b not in record.versions:
                raise ValueError(f"Specify two versions that exist for prompt template '{name}'")

            left = record.versions[version_a]
            right = record.versions[version_b]
            changed_fields: list[str] = []
            if left.system_prompt != right.system_prompt:
                changed_fields.append("system_prompt")
            if left.user_prompt_template != right.user_prompt_template:
                changed_fields.append("user_prompt_template")
            if list(left.variables) != list(right.variables):
                changed_fields.append("variables")
            if left.metadata != right.metadata:
                changed_fields.append("metadata")

            left_render = self._render_for_diff(left)
            right_render = self._render_for_diff(right)
            diff = "\n".join(
                difflib.unified_diff(
                    left_render.splitlines(),
                    right_render.splitlines(),
                    fromfile=f"{name}@v{version_a}",
                    tofile=f"{name}@v{version_b}",
                    lineterm="",
                )
            )
            return {
                "name": name,
                "version_a": version_a,
                "version_b": version_b,
                "changed_fields": changed_fields,
                "stable_prefix_analysis": self._build_stable_prefix_analysis(left, right),
                "diff": diff,
                "labels_a": record.labels_for_version(version_a),
                "labels_b": record.labels_for_version(version_b),
            }

    def get_create_stable_prefix_analysis(self, name: str) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name)
            return _initial_stable_prefix_analysis(record.latest_version())

    def get_update_stable_prefix_analysis(self, name: str, version: int) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name)
            if version <= 1 or version not in record.versions:
                raise ValueError(
                    f"Version {version} does not exist or is the first version of prompt template '{name}'"
                )
            return self._build_stable_prefix_analysis(
                record.versions[version - 1],
                record.versions[version],
            )

    def render_prompt(
        self,
        name: str,
        *,
        variables: dict[str, Any] | None = None,
        version: int | None = None,
        deployment_label: str | None = None,
        tool_definitions: str | None = None,
        rag_context: str | None = None,
        few_shot_examples: list[str] | None = None,
        chat_history: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        max_stable_prefix_chars: int = 5000,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._require_template(name)
            resolved = self._resolve_version(
                record, version=version, deployment_label=deployment_label
            )

            provided_variables = dict(variables or {})
            missing_variables = [
                variable for variable in resolved.variables if variable not in provided_variables
            ]
            if missing_variables:
                raise ValueError(
                    "Missing required prompt variables: " + ", ".join(sorted(missing_variables))
                )

            rendered_user_prompt = _fill_placeholders(
                resolved.user_prompt_template, provided_variables
            )
            sections: list[dict[str, str]] = []

            if tool_definitions:
                sections.append({"name": "tool_definitions", "content": str(tool_definitions)})
            sections.append({"name": "system_instructions", "content": resolved.system_prompt})
            if rag_context:
                sections.append({"name": "rag_context", "content": str(rag_context)})
            if few_shot_examples:
                sections.append(
                    {
                        "name": "few_shot_examples",
                        "content": "\n\n".join(str(example) for example in few_shot_examples),
                    }
                )
            if chat_history:
                sections.append(
                    {
                        "name": "chat_history",
                        "content": "\n".join(str(entry) for entry in chat_history),
                    }
                )
            if metadata:
                sections.append(
                    {
                        "name": "metadata",
                        "content": json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                    }
                )
            sections.append({"name": "user_query", "content": rendered_user_prompt})

            cache_alignment = cache_align_sections(sections)
            aligned_sections = cache_alignment["aligned_sections"]
            audit = audit_prompt_cacheability(aligned_sections)
            stability_guard = evaluate_prompt_stability(
                aligned_sections,
                max_stable_prefix_chars=max_stable_prefix_chars,
            )
            rendered_prompt = "\n\n".join(
                f"[{section['name']}]\n{section['content']}" for section in aligned_sections
            )
            return {
                "template": record.to_dict(include_versions=False),
                "resolved_version": resolved.to_dict(),
                "resolved_labels": record.labels_for_version(resolved.version),
                "sections": aligned_sections,
                "rendered_variables": provided_variables,
                "audit": audit,
                "cache_alignment": cache_alignment,
                "stability_guard": stability_guard,
                "cacheable_prefix": audit["cacheable_prefix"],
                "volatile_suffix": audit["volatile_suffix"],
                "rendered_prompt": rendered_prompt,
            }

    def _require_template(self, name: str, *, writable: bool = False) -> PromptTemplateRecord:
        if name not in self._templates and has_own_store() and name in self._defaults:
            record = deepcopy(self._defaults[name])
            if writable:
                self._templates[name] = record
            return record
        if name not in self._templates:
            raise ValueError(f"Unknown prompt template '{name}'")
        return self._templates[name]

    def _resolve_version(
        self,
        record: PromptTemplateRecord,
        *,
        version: int | None = None,
        deployment_label: str | None = None,
    ) -> PromptVersion:
        if version is not None and deployment_label is not None:
            raise ValueError("Specify either 'version' or 'deployment_label', not both")
        if deployment_label is not None:
            if deployment_label not in record.deployment_labels:
                raise ValueError(
                    f"Deployment label '{deployment_label}' not found for prompt template '{record.name}'"
                )
            version = record.deployment_labels[deployment_label]
        if version is None:
            version = record.latest_version().version
        if version not in record.versions:
            raise ValueError(
                f"Version {version} does not exist for prompt template '{record.name}'"
            )
        return record.versions[version]

    @staticmethod
    def _render_for_diff(version: PromptVersion) -> str:
        return (
            "[system_prompt]\n"
            f"{version.system_prompt}\n\n"
            "[user_prompt_template]\n"
            f"{version.user_prompt_template}\n\n"
            "[variables]\n"
            f"{', '.join(version.variables)}\n\n"
            "[metadata]\n"
            f"{version.metadata}"
        )

    @staticmethod
    def _build_stable_prefix_analysis(left: PromptVersion, right: PromptVersion) -> dict[str, Any]:
        stable_fields_changed: list[str] = []
        volatile_fields_changed: list[str] = []

        if left.system_prompt != right.system_prompt:
            stable_fields_changed.append("system_prompt")
        if left.user_prompt_template != right.user_prompt_template:
            volatile_fields_changed.append("user_prompt_template")
        if list(left.variables) != list(right.variables):
            volatile_fields_changed.append("variables")
        if left.metadata != right.metadata:
            volatile_fields_changed.append("metadata")

        stable_prefix_changed = bool(stable_fields_changed)
        return {
            "stable_sections": ["system_instructions"],
            "version_a_hash": _stable_prefix_hash(left),
            "version_b_hash": _stable_prefix_hash(right),
            "stable_prefix_changed": stable_prefix_changed,
            "stable_fields_changed": stable_fields_changed,
            "volatile_fields_changed": volatile_fields_changed,
            "impact": (
                "cache_prefix_changed" if stable_prefix_changed else "stable_prefix_unchanged"
            ),
        }
