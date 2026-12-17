"""Kessik rules on top of Freefall's gate.

Kessik is one assistant across Mac, phone and Reach; Reach is this operator. Its owner's
standing rules:

- A fixed deny list: Passwords, Keychain Access, Health and any password prompt
  (SecurityAgent, the Touch ID and authorization sheets). Screenshots go to a cloud
  model and the owner keeps passwords and health records on this Mac, so Reach never
  sends a screenshot while one of them is in front or visible, never opens one and
  never acts in one. No setting turns this off. Reach stops; it does not redact.
- Full access (`full_access = true`, the default here because the owner asked for it):
  Reach may act in any app except the deny list. With `full_access = false` it acts
  only in the apps of `allow_apps`.
- Reach never types into a password field.
- Reach never overwrites a field the person edited (FieldGuard).
"""

from __future__ import annotations

from dataclasses import dataclass, field

DENIED: dict[str, str] = {
    "com.apple.passwords": "Passwords",
    "com.apple.keychainaccess": "Keychain Access",
    "com.apple.health": "Health",
    "com.apple.securityagent": "a password prompt",
    "com.apple.coreautha": "a Touch ID prompt",
    "com.apple.localauthentication.uiagent": "a Touch ID prompt",
    "passwords": "Passwords",
    "keychain access": "Keychain Access",
    "health": "Health",
    "securityagent": "a password prompt",
    "coreautha": "a Touch ID prompt",
}
SECURE_ROLES = ("AXSecureTextField", "securetextfield", "password")


def denied(app: str | None) -> str | None:
    """The deny list name for a bundle id or app name, or None."""
    if not app:
        return None
    return DENIED.get(str(app).strip().strip('"').lower())


def deny_reason(name: str) -> str:
    return (f"{name} is on Reach's fixed deny list (Passwords, Keychain Access, Health, password prompts). "
            "Reach does not look at it or act in it.")


@dataclass
class AccessPolicy:
    full_access: bool = True
    allow_apps: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg) -> "AccessPolicy":
        return cls(bool(getattr(cfg, "full_access", True)), list(getattr(cfg, "allow_apps", []) or []))

    def check_app(self, app: str | None) -> str | None:
        """None when Reach may act in the app, else the reason it may not."""
        name = denied(app)
        if name:
            return deny_reason(name)
        if self.full_access or app is None:
            return None
        if str(app).lower() in {a.lower() for a in self.allow_apps}:
            return None
        return f"{app} is not in allow_apps and full access is off."

    def frame_refusal(self, front: str | None, visible: list[str] | None) -> str | None:
        """Why the current screen must not go to the model, or None."""
        for app in [front, *(visible or [])]:
            name = denied(app)
            if name:
                return deny_reason(name) + " Close or hide it, then ask again."
        return None


def secure_element(el: object) -> bool:
    if not isinstance(el, dict):
        return False
    text = f"{el.get('role') or ''} {el.get('subrole') or ''}".lower()
    return any(s.lower() in text for s in SECURE_ROLES) or bool(el.get("secure"))


def _key(el: dict) -> tuple:
    return (el.get("role"), el.get("title") or el.get("label") or el.get("placeholder") or el.get("id") or el.get("name"))


class FieldGuard:
    """Remembers text field values between element tables. A value that changed
    while Reach did not type into that field was edited by the person; Reach never
    types into it again in this session."""

    def __init__(self) -> None:
        self.values: dict[tuple, str] = {}
        self.ours: set[tuple] = set()
        self.edited: set[tuple] = set()

    def observe(self, elements) -> None:
        for el in elements or []:
            if not isinstance(el, dict) or "value" not in el or secure_element(el):
                continue
            k = _key(el)
            if k[1] is None:
                continue
            v = str(el.get("value") or "")
            if k in self.values and self.values[k] != v and k not in self.ours:
                self.edited.add(k)
            self.values[k] = v
            self.ours.discard(k)

    def typed(self, el: dict) -> None:
        """Reach is about to type into this field: its next change is Reach's own."""
        self.ours.add(_key(el))

    def refuses(self, el: object) -> str | None:
        if isinstance(el, dict) and _key(el) in self.edited:
            return "the person edited this field; Reach never overwrites it"
        return None
