"""Parse signed HKL-axis permutations and describe their handedness.

A transform such as ``l,-k,h`` reindexes integrated rows into the model setting. Its
determinant (+1 proper, -1 improper) decides whether the model's coordinates must also be
inverted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

_AXES = {"h": 0, "k": 1, "l": 2}
_AXIS_NAMES = ("h", "k", "l")


@dataclass(frozen=True)
class HklTransformInfo:
    """Exact parity metadata for one signed HKL-axis permutation.

    ``matrix`` follows GROND's column-vector convention,
    ``h_model = matrix @ h_input``.  The determinant is therefore the
    handedness of the basis change that is applied to the integrated rows.
    """

    canonical: str
    matrix: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    determinant: int
    parity: str
    proper: bool
    sign_paired_transform: str
    proper_canonical_transform: str
    coordinate_inversion_required_for_proper_canonicalization: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as a plain JSON-ready dictionary."""

        return asdict(self)


def _determinant_3x3(matrix: tuple[tuple[int, int, int], ...]) -> int:
    """Return the determinant of an integer 3x3 matrix."""

    a, b, c = matrix
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _canonical_from_matrix(matrix: tuple[tuple[int, int, int], ...]) -> str:
    """Spell a signed-permutation matrix as ``h,k,l``-style text, or ``identity``."""

    parts: list[str] = []
    for row in matrix:
        nonzero = [(index, value) for index, value in enumerate(row) if value]
        if len(nonzero) != 1 or nonzero[0][1] not in {-1, 1}:
            raise ValueError("HKL transform matrix must be a signed permutation")
        index, sign = nonzero[0]
        parts.append(("-" if sign < 0 else "") + _AXIS_NAMES[index])
    canonical = ",".join(parts)
    return "identity" if canonical == "h,k,l" else canonical


def _negate_matrix(
    matrix: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    """Return the matrix with every entry sign-flipped (the sign-paired transform)."""

    return tuple(tuple(-value for value in row) for row in matrix)  # type: ignore[return-value]


def parse_hkl_transform_info(spec: str | None) -> HklTransformInfo:
    """Parse and fully characterize a signed HKL-axis permutation."""

    text = "identity" if spec is None else str(spec).strip()
    if text.lower() in {"", "identity", "none", "h,k,l", "(h,k,l)"}:
        matrix = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    else:
        cleaned = text.lower().replace("(", "").replace(")", "").replace(" ", "")
        parts = cleaned.split(",")
        if len(parts) != 3:
            raise ValueError(f"HKL transform must look like 'h,k,l' or 'l,-k,h', got {spec!r}")
        rows: list[tuple[int, int, int]] = []
        used: set[int] = set()
        for part in parts:
            sign = 1
            token = part
            if token.startswith("+"):
                token = token[1:]
            elif token.startswith("-"):
                sign = -1
                token = token[1:]
            if token not in _AXES:
                raise ValueError(f"Unknown HKL transform axis {part!r} in {spec!r}")
            index = _AXES[token]
            if index in used:
                raise ValueError(f"HKL transform must be a permutation, got repeated axis in {spec!r}")
            used.add(index)
            row = [0, 0, 0]
            row[index] = sign
            rows.append(tuple(row))
        matrix = tuple(rows)  # type: ignore[assignment]

    determinant = _determinant_3x3(matrix)
    if determinant not in {-1, 1}:
        raise ValueError(f"HKL transform must have determinant +/-1, got det={determinant} for {spec!r}")
    canonical = _canonical_from_matrix(matrix)
    sign_paired = _canonical_from_matrix(_negate_matrix(matrix))
    proper_canonical = canonical if determinant == 1 else sign_paired
    return HklTransformInfo(
        canonical=canonical,
        matrix=matrix,
        determinant=determinant,
        parity="proper" if determinant == 1 else "improper",
        proper=determinant == 1,
        sign_paired_transform=sign_paired,
        proper_canonical_transform=proper_canonical,
        coordinate_inversion_required_for_proper_canonicalization=determinant == -1,
    )
