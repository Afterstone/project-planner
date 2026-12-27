# Gotchas

Undocumented pitfalls and workarounds worth knowing before editing this repo.

## SQLModel forward references

SQLModel does not understand the stringified annotations produced by `from __future__ import annotations`. When a `Relationship()` annotation is a string such as `'list[Child]'` or `'Child | None'`, SQLModel cannot infer the target and SQLAlchemy fails at mapper configuration.

Use `Mapped[...]` annotations and pass an explicit SQLAlchemy `relationship(...)` through `sa_relationship`:

```python
from sqlalchemy.orm import Mapped, relationship

class Parent(SQLModel, table=True):
    children: Mapped[list[Child]] = Relationship(
        sa_relationship=relationship(
            "Child",
            back_populates="parent",
            cascade="all, delete-orphan",
        )
    )
```

Keep `back_populates` aligned on both sides. Python 3.14's lazy annotations (PEP 649) make unquoted forward references work at runtime without the future import, but `ty` reports them as `unresolved-reference`; the `Mapped` + explicit `relationship` form satisfies both runtime and `ty`.
